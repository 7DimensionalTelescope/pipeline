"""In-memory snapshot of input image headers for ImCoadd.

``InputHeaderSet`` reads each input FITS header exactly once at construction
and exposes mask-aware aggregate quantities and a ``coadd_header`` property.
Downstream coadd code never re-reads FITS for header info; it mutates the
snapshot headers in place (e.g. ``zpscale`` stamps FLXSCALE, ``bkgsub`` stamps
BACKTYPE) so the snapshot stays the single source of truth.
"""

from __future__ import annotations

import os
from typing import Any, Iterable

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.table import Table
from astropy.coordinates import Angle

from ..const import REF_DIR
from ..utils import get_basename
from ..utils.tile import is_ris_tile, find_ris_tile
from .const import CORE_KEYS, HOMOGENEOUS_KEYS
from .background_qa import SIGMA_QUANTILES


_EXTREMA_CARDS = {"seeing": "SEEMAX", "ellipticity": "ELLMAX", "depth": "DEPMIN"}


def _extrema_card(metric: str, key: str, lower_is_better: bool) -> str:
    """Header card for a metric's worst value, derived from its key when not canonical."""
    suffix = "MAX" if lower_is_better else "MIN"
    return _EXTREMA_CARDS.get(metric) or (key[: 8 - len(suffix)].upper() + suffix)


class InputHeaderSet:
    """Snapshot of input image headers with a selection mask.

    Headers are kept mutable so processing steps can stamp per-image cards
    (FLXSCALE, BACKTYPE, ...) onto the snapshot. All aggregates and
    ``coadd_header`` reflect only the unmasked entries.
    """

    def __init__(self, names: list[str], headers: list[fits.Header]):
        if len(names) != len(headers):
            raise ValueError(f"names ({len(names)}) and headers ({len(headers)}) length mismatch")
        self._names: list[str] = list(names)
        self._headers: list[fits.Header] = list(headers)
        self._mask: np.ndarray = np.ones(len(self._names), dtype=bool)
        # One identity per snapshot: coadd_header rebuilds on every access, but the
        # product it describes is a single image (see coadd_header).
        self._coadd_image_id: str | None = None
        self.coadd_provenance: dict[str, tuple] = {}
        self.selection_metrics: dict[str, tuple[str, str]] = {}
        self.output_filter: str | None = None
        self.pinned_center: str | None = None
        self.input_label: str = "single exposures"
        self.extra_core_keys: tuple = ()
        self.max_core_keys: tuple = ()
        # kept out of coadd_provenance: that dict feeds _guard_coadd_identity
        self.multi_epoch: bool | None = None
        self.run_cards: dict[str, tuple] = {}  # input-dependent cards, likewise not identity

    @classmethod
    def from_files(cls, paths: list[str]) -> "InputHeaderSet":
        return cls(
            names=[get_basename(p) for p in paths],
            headers=[fits.getheader(p) for p in paths],
        )

    # ---------- mask API ----------

    @property
    def mask(self) -> np.ndarray:
        """Copy of the active-input mask (True = included)."""
        return self._mask.copy()

    def set_mask(self, mask: Iterable[bool]) -> None:
        mask = np.asarray(list(mask), dtype=bool)
        if mask.shape != self._mask.shape:
            raise ValueError(f"mask shape {mask.shape} != expected {self._mask.shape}")
        self._mask = mask

    def exclude(self, image_names: Iterable[str]) -> None:
        drop = set(image_names)
        self._mask = np.array([n not in drop for n in self._names], dtype=bool) & self._mask

    def reset_mask(self) -> None:
        self._mask = np.ones(len(self._names), dtype=bool)

    # ---------- accessors (respect mask) ----------

    @property
    def names(self) -> list[str]:
        return [n for n, m in zip(self._names, self._mask) if m]

    @property
    def headers(self) -> list[fits.Header]:
        return [h for h, m in zip(self._headers, self._mask) if m]

    def __getitem__(self, key: int | str) -> fits.Header:
        if isinstance(key, int):
            image_name = self.names[key]
            return self._headers[self._names.index(image_name)]
        if isinstance(key, str):
            if key not in self.names:
                raise KeyError(f"image {key!r} not in unmasked set")
            return self._headers[self._names.index(key)]
        raise TypeError(f"InputHeaderSet indices must be int or str, not {type(key).__name__}")

    def __len__(self) -> int:
        return int(self._mask.sum())

    def __iter__(self):
        return iter(self.headers)

    def values(self, key: str) -> list:
        """Per-image values of ``key`` over the unmasked set (None where missing)."""
        return [h.get(key) for h in self.headers]

    def values_any(self, *keys: str) -> list:
        """Per-image value of the first of ``keys`` the header carries (None when it carries none)."""
        return [value for value, _ in self.values_any_with_key(*keys)]

    def values_any_with_key(self, *keys: str) -> list[tuple]:
        """Per-image ``(value, key)`` of the first of ``keys`` the header carries; ``(None, None)`` for neither."""
        return [next(((h[k], k) for k in keys if h.get(k) is not None), (None, None)) for h in self.headers]

    def unique(self, key: str) -> list:
        """Distinct non-None values of ``key`` across unmasked inputs."""
        return list(set(v for v in self.values(key) if v is not None))

    def aggregate(self, key: str) -> Any:
        """Single representative value over unmasked inputs.

        Dispatch by belonging:
            - ``HOMOGENEOUS_KEYS``: assumed uniform -> first non-None value.
            - otherwise (inhomogeneous / unknown): derive a representative
              (numeric mean, "MIXED" for strings; None on type-heterogeneity).
        Returns None if the key is absent everywhere."""
        vals = self.values(key)
        non_none = [v for v in vals if v is not None]
        if not non_none:
            return None
        if key in HOMOGENEOUS_KEYS:
            return non_none[0]
        if all(v == non_none[0] for v in non_none):
            return non_none[0]
        # exclude bool (subclass of int) to avoid averaging True/False
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_none):
            return float(np.mean(non_none))
        if all(isinstance(v, str) for v in non_none):
            return "MIXED"
        return None

    def check_uniqueness(self, keys: Iterable[str], logger=None) -> None:
        """Log a warning for each ``key`` whose value differs across unmasked inputs."""
        for key in keys:
            if len(self.unique(key)) > 1:
                msg = f"Multiple {key} found. Using the first one."
                if logger is not None:
                    logger.warning(msg)
                else:
                    print(msg)

    # ---------- representative quantities (unmasked subset) ----------

    @property
    def obj(self) -> str | None:
        vals = self.unique("OBJECT")
        return vals[0] if vals else None

    @property
    def filter(self) -> str | None:
        vals = self.unique("FILTER")
        return vals[0] if vals else None

    @property
    def camera_gain(self) -> float | None:
        vals = self.unique("GAIN")
        return vals[0] if vals else None

    @property
    def total_exptime(self) -> float | None:
        """Sum of EXPTIME over unmasked inputs; None if the key is absent everywhere."""
        vals = [v for v in self.values("EXPTIME") if v is not None]
        if not vals:
            return None
        return float(np.sum(vals))

    @property
    def mean_mjd(self) -> float | None:
        """Mean MJD over unmasked inputs; None if no time key is present anywhere.

        Tries each header in priority order: MJD → MJD-OBS → JD → DATE-OBS,
        converting to MJD as needed (JD − 2400000.5; DATE-OBS parsed by astropy).
        """
        mjds = []
        for h in self.headers:
            if h.get("MJD") is not None:
                mjds.append(float(h["MJD"]))
            elif h.get("MJD-OBS") is not None:
                mjds.append(float(h["MJD-OBS"]))
            elif h.get("JD") is not None:
                mjds.append(float(h["JD"]) - 2400000.5)
            elif h.get("DATE-OBS") is not None:
                mjds.append(float(Time(h["DATE-OBS"]).mjd))
        if not mjds:
            return None
        return float(np.mean(mjds))

    @property
    def mean_dateloc(self) -> str | None:
        """JD-averaged DATE-LOC as ISO string; None if absent."""
        vals = [v for v in self.values("DATE-LOC") if v is not None]
        if not vals:
            return None
        jds = [Time(v).jd for v in vals]
        return Time(float(np.mean(jds)), format="jd").isot

    @property
    def _flxscales(self) -> list[float]:
        """Per-image flux scaling, unity where unstamped (zpscale off scales no pixels)."""
        return [1.0 if f is None else f for f in self.values("FLXSCALE")]

    @property
    def coadd_satur_level(self) -> float | None:
        """Conservative saturation: min over SATURATE * FLXSCALE."""
        satur = self.values("SATURATE")
        if any(s is None for s in satur):
            return None
        return float(np.min([s * f for s, f in zip(satur, self._flxscales)]))

    @property
    def coadd_egain(self) -> float | None:
        """Effective EGAIN for the coadd.

        Naive sum(EGAIN/FLXSCALE): no footprint thinning, no median penalty. Every
        in-memory combine (mean/median/clipped) OVERRIDES it with the footprint-exact
        per-pixel gain map; only legacy SWarp-combined products keep this value.
        """
        egain = self.values("EGAIN")
        if any(e is None for e in egain):
            return None
        return float(np.sum([e / f for e, f in zip(egain, self._flxscales)]))

    def coadd_measured_egain(self, key: str) -> float | None:
        """Naive sum(key/FLXSCALE) of EGAINEMP or EGAINSD; None when an input lacks it."""
        values = self.values(key)
        if any(v is None for v in values):
            return None
        return float(np.sum([v / f for v, f in zip(values, self._flxscales)]))

    @property
    def coadd_backtype(self) -> str | None:
        """BACKTYPE for the coadd; "MIXED" if inputs disagree; None before bkgsub stamps it."""
        return self.aggregate("BACKTYPE")

    @property
    def coadd_ppflag(self) -> int | None:
        """PPFLAG for the coadd: every compromise any ingredient carries."""
        from ..preprocess.ppflag import propagate_ppflag

        values = [v for v in self.values("PPFLAG") if v is not None]
        return propagate_ppflag(*values) if values else None

    @property
    def coadd_selection_extrema(self) -> dict[str, tuple[float, str]]:
        """Worst value among the coadded inputs, per metric the selection used."""
        from ..select.select import CATEGORICAL_METRICS, THRESHOLD_DEFAULT_CUTS, collect_metrics, directions_of

        metrics = {name: ((key,), direction) for name, (key, direction) in self.selection_metrics.items()}
        table, used_keys = collect_metrics(self.names, self.headers, metrics=metrics or None)
        directions = directions_of(table)
        extrema = {}
        for metric in table.colnames:
            if metric == "name" or metric in CATEGORICAL_METRICS or metric in THRESHOLD_DEFAULT_CUTS:
                continue
            values = np.asarray(table[metric], dtype=float)
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            lower_is_better = directions[metric] == "lower"
            card = _extrema_card(metric, used_keys[metric], lower_is_better)
            extrema[card] = (
                float(values.max() if lower_is_better else values.min()),
                f"Worst {used_keys[metric]} among the coadded inputs",
            )
        return extrema

    # ---------- deprojection center for SWarp ----------

    @property
    def is_tile_center(self) -> bool:
        """True if OBJECT matches a RIS tile (predefined sky-grid center)."""
        return is_ris_tile(self.obj)

    @property
    def deprojection_center(self) -> str:
        """RA,Dec string for SWarp's CENTER_TYPE=MANUAL.
        Tile objects use the predefined sky-grid center; otherwise fall back
        to the first unmasked frame's OBJCTRA/OBJCTDEC."""
        if self.pinned_center:
            ra, dec = (value.strip().replace(" ", ":") for value in str(self.pinned_center).split(","))
            return f"{ra},{dec}"
        obj = self.obj
        # 	Tile object (e.g. T01026)
        if self.is_tile_center:
            skygrid_table = Table.read(os.path.join(REF_DIR, "skygrid.fits"))
            idx_tile = skygrid_table["tile"] == find_ris_tile(obj)
            ra = Angle(skygrid_table["ra"][idx_tile][0], unit="deg")
            objra = ra.to_string(unit="hourangle", sep=":", pad=True)
            dec = Angle(skygrid_table["dec"][idx_tile][0], unit="deg")
            objdec = dec.to_string(unit="degree", sep=":", pad=True, alwayssign=True)
        # 	Non-Tile object
        else:
            objra = self[0]["OBJCTRA"]
            objdec = self[0]["OBJCTDEC"]
            # images from <~ 2024-03 has space-separated OBJCTRA/OBJCTDEC
            objra = objra.replace(" ", ":")
            objdec = objdec.replace(" ", ":")
        return f"{objra},{objdec}"

    # ---------- coadd metadata header ----------

    @property
    def coadd_header(self) -> fits.Header:
        """Coadd metadata header, freshly built from the unmasked snapshot.
        Carries no WCS; callers (e.g. coadd_with_numpy) overlay it onto a
        WCS-bearing base. Keys absent or value-None are skipped.

        Rebuilt on every access so it picks up cards later steps stamp onto the
        snapshot, but IMAGEID is minted once per instance: one snapshot describes
        one coadd, and a second access must not hand it a new identity."""
        # 	Get Header info
        mjd = self.mean_mjd
        dateobs = Time(mjd, format="mjd").isot if mjd is not None else None
        jd = Time(mjd, format="mjd").jd if mjd is not None else None
        # gain = (2 / 3) * len(self) * self.camera_gain

        header = fits.Header()

        # 	Get Select Header Keys from Base Image
        # Aggregate from unmasked inputs: common value if all agree; mean for
        # numerics; "MIXED" for strings; drop on heterogeneous types.
        for key in (*CORE_KEYS, *self.extra_core_keys):
            if key == "FILTER" and self.output_filter:
                val = self.output_filter
            elif key in self.max_core_keys:
                numbers = [v for v in self.values(key) if isinstance(v, (int, float)) and not isinstance(v, bool)]
                val = max(numbers) if numbers else None
            else:
                val = self.aggregate(key)
            if val is not None:
                header[key] = val

        # 	Additional Header Information
        # Specially handled: time keys (uniform mean), totals, and coadd-specific aggregates.
        keywords_to_update = {
            "DATE-OBS": (dateobs, "Time of observation (UTC) for coadded image"),
            "DATE-LOC": (self.mean_dateloc, "Time of observation (local) for coadded image"),
            "EXPTIME":  (self.total_exptime, "[s] Total exposure duration for coadded image"),
            "EXPOSURE": (self.total_exptime, "[s] Total exposure duration for coadded image"),
            "MJD":      (mjd, "Modified Julian Date at start of observations for coadded image"),
            "MJD-OBS":  (mjd, "Modified Julian Date at start of observations for coadded image"),
            "JD":       (jd, "Julian Date at start of observations for coadded image"),
            "SKYVAL":   (0, "SKY MEDIAN VALUE (Subtracted)"),
            "EGAIN":    (self.coadd_egain, "Effective EGAIN for coadded image (e-/ADU)"),  # swarp calculates it as GAIN, but irreproducible.
            "SATURATE": (self.coadd_satur_level, "Conservative saturation level for coadded image"),  # let swarp handle this
            "BACKTYPE": (self.coadd_backtype, "Background subtraction type for coadded image"),
            "BACKEST":  (self.aggregate("BACKEST"), "10-NMAD-clipped mean (default) or MMM (crowded)"),
            "PPFLAG":   (self.coadd_ppflag, "Preprocessing quality flag (OR of coadded inputs)"),
            "M_EPOCH":  (self.multi_epoch, "Multi-epoch (deep) coadd"),
            "INEGAIN":  (self.aggregate("EGAIN"), "[e-/ADU] EGAIN of the inputs (mean)"),  # the BACKOFF noise reference of the coadd
            "INSKY":    (self.aggregate("BACKVAL"), "[ADU] BACKVAL of the inputs (mean)"),
        }  # fmt: skip
        for k in range(SIGMA_QUANTILES):  # the inputs' additive-noise quantiles, the same reference's mixture
            keywords_to_update[f"NOISQ{k + 1:02d}"] = (
                self.aggregate(f"NOISQ{k + 1:02d}"),
                f"[ADU] Inputs' additive noise sigma, quantile {2 * k + 1}/{2 * SIGMA_QUANTILES}",
            )
        keywords_to_update.update(self.coadd_provenance)
        keywords_to_update.update(self.coadd_selection_extrema)
        keywords_to_update.update(self.run_cards)
        for key, (value, comment) in keywords_to_update.items():
            if value is not None:
                header[key] = (value, comment)
        header["EGAINEMP"] = (self.coadd_measured_egain("EGAINEMP"), "[e-/ADU] Inputs' EGAINEMP carried to the coadd")
        header["EGAINSD"] = (self.coadd_measured_egain("EGAINSD"), "[e-/ADU] Inputs' EGAINSD carried to the coadd")

        # 	Names of coadded single images
        for nn, (name, input_header) in enumerate(zip(self.names, self.headers)):
            header[f"IMG{nn:0>5}"] = (name, self.input_label)
            image_id = str(input_header.get("IMAGEID") or "").strip()
            if image_id:
                header[f"IID{nn:0>5}"] = (image_id, f"IMAGEID of IMG{nn:0>5}")
            bpmid = str(input_header.get("BPMID") or "").strip()
            if bpmid:
                header[f"BPM{nn:0>5}"] = (bpmid, f"BPMID of IMG{nn:0>5}")

        units = sorted({u for h in self.headers if (u := str(h.get("TELESCOP") or "").strip())})
        if units:
            header["NUNITS"] = (len(units), "Number of distinct 7DT units combined")
            joined = ",".join(units)
            if len(joined) > 68:  # one card; NUNITS and IMG##### still carry the full truth
                joined = joined[:65] + "..."
            header["UNITS"] = (joined, "Units combined (TELESCOP names only one)")

        from .. import __version__

        header["PIPE_VER"] = (str(__version__), "Last Run Sciproc Pipeline Version")

        from ..preprocess.utils import add_image_id

        if self._coadd_image_id is None:
            add_image_id(header)
            self._coadd_image_id = header["IMAGEID"]
        else:
            header["IMAGEID"] = (self._coadd_image_id, "Unique ID of the image")

        return header
