import os
from dataclasses import dataclass
from typing import List, Tuple
from collections import defaultdict
from pathlib import Path

from ..utils import equal_in_keys, collapse, swap_ext, atleast_1d
from ..utils.header import get_header
from .. import const
from ..utils import lapse

from .utils import subtract_half_day, get_gain, get_nightdate, add_a_day
from .utils import strip_binning, format_binning, strip_exptime, format_exptime, strip_gain, format_camera, format_gain
from .cam_tracker import get_camera_serial
from .db import unified_names_from_paths

# auxiliary planes that live beside the images they describe, not science data
AUXILIARY_FILE_SUFFIXES = (
    "_srcmask",
    "_fovmask",
    "_bpmask",
    "_footprint",
    "_counts",
    "_mask",
    "_bkg",
    "_bkgrms",
    "_ivar",
    "_egain",
    "_acf",
)


@dataclass(frozen=True, slots=True)
class NameType:
    """What the filename says a file is; a config reuses kind for its config_type and exposure_type for ToO."""

    kind: str | None = None  # raw / master / calibrated, or the config_type of a .yml
    exposure_type: str | None = None  # bias / dark / flat / science (+ sig variants), or ToO for a config
    image_type: str | None = None  # image_qa.image_type: single / coadd / diff / white, or a master's exposure_type
    product_type: str | None = None  # image / weight / catalog / mask, or config for a .yml

    def __iter__(self):
        return iter((self.kind, self.exposure_type, self.image_type, self.product_type))

    @property
    def is_config(self) -> bool:
        return self.product_type == const.NAME_TYPE_CONFIG

    @property
    def is_too(self) -> bool:
        return self.is_config and bool(self.exposure_type)


# # class Path7DS:
# class NameHandlerDeprecated:
#     """
#     Parser for 7DT fits file names that relies on strig split("_"), which is
#     faster than a full regex.
#     obsdata: 7DT11_20250102_050704_T00223_m425_1x1_100.0s_0001.fits
#     (outdated) processed: calib_7DT11_T09282_20241017_060927_m425_100.fits
#     processed: T09282_m425_7DT11_100s_20241017_060927.fits
#     """

#     def __init__(self, filename: str | Path):
#         if isinstance(filename, Path):
#             filename = str(filename)
#         elif not isinstance(filename, str):
#             raise TypeError("Input must be str or pathlib.Path")

#         # pathlib-like attr
#         self.path = os.path.abspath(filename)
#         self.basename = os.path.basename(filename)
#         self.stem, self.ext = os.path.splitext(self.basename)
#         if self.ext != ".fits":
#             raise ValueError("Not a FITS file")
#         self.parts = self.stem.split("_")

#         self._n_binning = None  # will be filled lazily
#         self.exists = os.path.exists(self.path)

#         if self.type == "raw_image":
#             self.parse_raw()
#         else:
#             self.parse_processed()

#     def __repr__(self):
#         return str(self.file)

#     @property
#     def type(self):
#         # raw
#         if self.stem.startswith("7DT"):
#             return "raw_image"
#         # processsed
#         else:
#             if "subt" in self.stem:
#                 image_type = "subtracted_image"
#             elif "coadd" in self.stem:
#                 image_type = "coadded_image"
#             else:
#                 image_type = "processed_image"

#             product_type = ""
#             if self.stem.endswith("_cat.fits"):
#                 product_type = "catalog"
#             if self.stem.endswith("_weight.fits"):
#                 product_type = "weight"

#             return "_".join([image_type, product_type])

#     @property
#     def n_binning(self) -> int:
#         """lazy"""
#         if self._n_binning is not None:
#             return self._n_binning
#         header = fits.getheader(self.path)
#         return header["XBINNING"]

#     @property
#     def datetime(self):
#         return self.date + "_" + self.hms

#     def nightdate(self):
#         return subtract_half_day(self.datetime)

#     @property
#     def raw_basename(self):
#         return f"{self.unit}_{self.date}_{self.hms}_{self.obj}_{self.filter}_{format_binning(self.n_binning)}_{format_exptime(self.exptime, type=self.type)}.fits"

#     @property
#     def processed_basename(self):
#         return f"{self.obj}_{self.filter}_{self.unit}_{self.date}_{self.hms}_{format_exptime(self.exptime, type=self.type)}.fits"

#     @property
#     def conjugate(self):
#         if self.type == "raw_image":
#             return self.processed_basename
#         else:
#             return self.raw_basename

#     def parse_raw(self):
#         """e.g., 7DT11_20250102_050704_T00223_m425_1x1_100.0s_0001.fits"""
#         self.unit = self.parts[0]
#         self.date = self.parts[1]
#         self.hms = self.parts[2]
#         self.obj = self.parts[3]
#         self.filter = self.parts[4]
#         self._n_binning = strip_binning(self.parts[5])
#         self.exptime = strip_exptime(self.parts[6])

#     def parse_processed(self):
#         self.obj = self.parts[0]
#         self.filter = self.parts[1]
#         self.unit = self.parts[2]
#         self.exptime = strip_exptime(self.parts[3])
#         self.date = self.parts[4]
#         self.hms = self.parts[5]


# vectorized version of above
class NameHandler:
    """
    Parser for 7DT fits file names that relies on strig split("_"), which is
    faster than a full regex.

    Accepts:
      - single filename (str or Path)
      - list/tuple of filenames (mix of str/Path OK)

    All attributes (`date`, `hms`, `obj`, etc.) will be either a single
    value or a list of values, matching your input.

    CAVEAT: For NINA filenames, only raw -> processed supported
    """

    def __init__(
        self, filenames: str | Path | list[str] | list[Path], nightdate_only: bool = False, type_only: bool = False
    ):
        # lapse("start NameHandler init", reset=True)

        # --- 1. Normalize input to a list of strings ---
        if isinstance(filenames, (str, Path)):
            self.input = [str(filenames)]
            self._single = True
        elif isinstance(filenames, (list, tuple)):
            self.input = [str(f) for f in filenames]
            self._single = len(self.input) == 1
        else:
            raise TypeError("Input must be str, Path, or list/tuple of them")

        # --- 4. Parse nightdate from the dirname if available ---
        self.nightdate = [get_nightdate(p) for p in self.input]
        if nightdate_only:
            # fast mode
            return
        # lapse("for nightdate construction")
        if self.nightdate[0] and (self.nightdate[0] < "2024-05-28"):
            use_db_unified_names = True
        else:
            use_db_unified_names = False

        # --- 2. Build the filesystem-related attributes as lists ---
        self.abspath = [os.path.abspath(f) for f in self.input]
        # lapse("for abspath construction")

        self.basename = [os.path.basename(p) for p in self.abspath]
        # an "extension" that begins with a digit is a fractional exptime (dark_0.1s_...), not an extension
        self.ext = ["" if ext[1:2].isdigit() else ext for ext in (os.path.splitext(b)[1] for b in self.basename)]
        self.stem = [b[: len(b) - len(ext)] for b, ext in zip(self.basename, self.ext)]
        is_config = [
            ext == ".yml" or (ext in ("", ".log", ".txt") and self._is_config_stem(stem))
            for stem, ext in zip(self.stem, self.ext)
        ]
        frames = [i for i, config in enumerate(is_config) if not config]
        registered_gains = [None] * len(self.abspath)
        if use_db_unified_names and frames:
            unified_basenames, gains = unified_names_from_paths([self.abspath[i] for i in frames], with_gain=True)
            # lapse("for unified name construction")
            for i, unified, gain in zip(frames, unified_basenames, gains):
                registered_gains[i] = gain
                if unified:
                    self.basename[i] = unified
                    self.stem[i], self.ext[i] = os.path.splitext(unified)
        # lapse("for skipping unified name construction")
        # lapse("for basename construction")
        # lapse("for stem and ext construction")

        # if any(ext != ".fits" for ext in self.ext):
        #     raise ValueError("One or more inputs are not FITS files")

        self.parts = [stem.split("_") for stem in self.stem]
        # lapse("for parts construction")

        # --- 3. Determine raw vs processed for each input ---
        type_hints = [
            const.NAME_TYPE_RAW if const.RAWDATA_DIR in p else None for p in self.abspath
        ]  # this is ad-hoc for <=2024 path parsing
        # lapse("for type hint construction")

        self.type = []
        for i, (parts, stem, type_hint) in enumerate(zip(self.parts, self.stem, type_hints)):
            # config
            if is_config[i]:
                self.type.append(self._detect_config_type(parts))
                # a config stem names its night, so the search may run past the directory (an image's date token is not one)
                self.nightdate[i] = get_nightdate(self.input[i], use_dirname=False)
            # image
            else:
                self.type.append(self._detect_image_type(stem, type_hint))
        # lapse("for type construction")

        if type_only:
            # fast mode: classification without per-file parsing (raw names can cost a DB query)
            return

        # --- 5. Parse each file into its components ---
        units, dates, hmses, objs, filters, nbinnings, exptimes, gains, cameras = [], [], [], [], [], [], [], [], []
        deferred = []
        for i, (parts, typ, nightdate) in enumerate(zip(self.parts, self.type, self.nightdate)):
            parser_kwargs = {}
            # images
            if typ.kind == const.NAME_TYPE_RAW:
                parsing_func = self._parse_raw
            elif typ.kind == const.NAME_TYPE_MASTER:
                parsing_func = self._parse_master
            elif typ.kind == const.NAME_TYPE_STABLE:
                parsing_func = self._parse_stable
            elif typ.kind == const.NAME_TYPE_CALIBRATED:
                parsing_func = self._parse_processed
            # configs
            elif typ.kind == const.CONFIG_TYPE_SCIENCE:
                parser_kwargs["is_too"] = typ.is_too
                parsing_func = self._parse_sciproc_config
            elif typ.kind == const.CONFIG_TYPE_PREPROCESS:
                parser_kwargs["is_too"] = typ.is_too
                parsing_func = self._parse_preproc_config
            elif typ.kind == const.CONFIG_TYPE_CROSSFILTER:
                parsing_func = self._parse_crossfilter_config

            if parsing_func is self._parse_raw:
                # defer unparseable raw names: their DB lookups are batched after the loop
                parsed = self._parse_raw(parts, defer_db=True)
                if parsed is None:
                    deferred.append(i)
                    parsed = (None,) * 9
                unit, date, hms, obj, filte, nbin, exptime, gain, camera = parsed
            else:
                unit, date, hms, obj, filte, nbin, exptime, gain, camera = parsing_func(parts, **parser_kwargs)

            units.append(unit)
            hmses.append(hms)
            objs.append(obj)
            filters.append(filte)
            nbinnings.append(nbin)
            exptimes.append(exptime)
            gains.append(gain)
            cameras.append(camera)

            # override date if nightdate available; vice versa. (some nightdates have multiple dates by TCSpy error)
            if nightdate:
                pass
                # date = add_half_day(nightdate)  # this can mutate the true date crossing midnight
            elif date is not None and typ.kind != const.NAME_TYPE_STABLE and not typ.is_config:
                nightdate = subtract_half_day(date + "_" + hms if hms is not None else date)  # hms None for masters
                self.nightdate[i] = nightdate
            dates.append(date)

        if deferred:
            names = []
            for i in deferred:
                fp = "_".join(self.parts[i])
                names.append(fp if fp.endswith(".fits") else fp + ".fits")
            resolved = unified_names_from_paths(names)
            for i, uf in zip(deferred, resolved):
                unit, date, hms, obj, filte, nbin, exptime, gain, camera = self._parse_raw(
                    self.parts[i], unified_filename=uf or ""
                )
                units[i], hmses[i], objs[i], filters[i] = unit, hms, obj, filte
                nbinnings[i], exptimes[i], gains[i], cameras[i] = nbin, exptime, gain, camera
                dates[i] = date
                if not self.nightdate[i] and date is not None:
                    self.nightdate[i] = subtract_half_day(date + "_" + hms if hms is not None else date)

        if self._single:
            self.abspath = self.abspath[0]
            self.basename = self.basename[0]
            self.stem = self.stem[0]
            self.ext = self.ext[0]
            self.parts = self.parts[0]
            self.type = self.type[0]
        # lapse("for the parsing loop")

        # --- 5. Attach them as lists (or scalar if single) ---
        self.unit = units if not self._single else units[0]
        self.nightdate = self.nightdate if not self._single else self.nightdate[0]
        self.date = dates if not self._single else dates[0]
        self.hms = hmses if not self._single else hmses[0]
        self.obj = objs if not self._single else objs[0]
        self.filter = filters if not self._single else filters[0]
        self._n_binning = nbinnings if not self._single else nbinnings[0]
        self._gain = gains if not self._single else gains[0]
        self._registered_gain = registered_gains if not self._single else registered_gains[0]
        self._camera = cameras if not self._single else cameras[0]
        self.exptime = exptimes if not self._single else exptimes[0]
        self.exposure = self.exptime
        # lapse("for singling")

    def _handle_yml(self):
        self.type = [self._detect_config_type(parts) for parts in self.parts]
        for i, (typ, parts) in enumerate(zip(self.type, self.parts)):
            if typ.kind == const.CONFIG_TYPE_PREPROCESS:
                parsing_func = self._parse_preproc_config
            elif typ.kind == const.CONFIG_TYPE_SCIENCE:
                parsing_func = self._parse_sciproc_config
            elif typ.kind == const.CONFIG_TYPE_CROSSFILTER:
                parsing_func = self._parse_crossfilter_config

            unit, date, hms, obj, filte, nbin, exptime, gain, camera = parsing_func(parts)

    def __repr__(self):
        # when list: show first few
        if hasattr(self, "_single") and not self._single:
            return f"<NameHandler of {len(self.abspath) if not self._single else 1} files>"
        return f"<NameHandler {self.basename}>"

    @property
    def exists(self):
        if getattr(self, "_single", False):
            return os.path.exists(self.abspath)
        else:
            return [os.path.exists(p) for p in self.abspath]

    @staticmethod
    def _is_config_stem(stem: str) -> bool:
        """Stem of a log, a comments file or a bare name: a config has a nightdate or filter token and no token of an image."""
        parts = stem.split("_")
        if get_nightdate(parts[0]):
            # {nightdate}_{unit}
            return len(parts) > 1
        prefixes = ("BIAS", "DARK", "FLAT", "LIGHT", "bias", "dark", "bpmask", "flat") + const.STABLE_TYPES
        if stem.startswith(prefixes) or "coadd" in parts or any(p[:3] == "7DT" and p[3:5].isdigit() for p in parts):
            return False
        known = set(const.ALL_FILTERS) | {const.WHITE_FILTER}
        return any(p in known or get_nightdate(p) for p in parts[1:])

    @staticmethod
    def _detect_config_type(parts: list[str]) -> "NameType":
        """
        NameType fields:
        kind:   preprocess / science / crossfilter
        exposure_type: None / ToO
        image_type:    None
        product_type:  config
        """
        # is_too = "ToO" in parts
        if len(parts) < 2:
            raise ValueError(f"Invalid number of parts for config: {parts}")
        is_too = const.NAME_TYPE_TOO in parts
        if get_nightdate(parts[0]):
            # preprocess is {date}_{unit}; a multi-epoch sciproc config is {obj}_{filter}
            kind = const.CONFIG_TYPE_PREPROCESS
        elif const.WHITE_FILTER in parts[1:]:
            kind = const.CONFIG_TYPE_CROSSFILTER
        else:
            kind = const.CONFIG_TYPE_SCIENCE
        return NameType(kind, const.NAME_TYPE_TOO if is_too else None, product_type=const.NAME_TYPE_CONFIG)

    @staticmethod
    def _config_filter_index(parts: list[str]) -> int:
        """Filter token of a science or white config stem: the one before the nightdate, else the first filter name after the object, else parts[1]."""
        for k in range(2, len(parts)):
            if get_nightdate(parts[k]):
                return k - 1
        known = set(const.ALL_FILTERS) | {const.WHITE_FILTER}
        return next((k for k in range(1, len(parts)) if parts[k] in known), 1)

    @staticmethod
    def _detect_image_type(stem: str, type_hint: str = None) -> "NameType":
        """Classify a filename stem into a NameType.

        Fields:
        kind:   raw / master / calibrated
        exposure_type: bias / dark / flat / science (+ the sig variants)
        image_type:    single / coadd / diff / white, or the exposure_type of a master
        product_type:  image / weight / catalog / mask
        """
        token = stem.partition("_")[0]
        if token in const.STABLE_TYPES:
            return NameType(const.NAME_TYPE_STABLE, token, token, const.NAME_TYPE_IMAGE)

        # raw/master/processed
        if (stem[:3] == "7DT" and stem[3:5].isdigit()) or stem.startswith(("BIAS", "DARK", "FLAT", "LIGHT")):
            kind = const.NAME_TYPE_RAW
        elif stem.startswith(("bias", "dark", "bpmask", "flat")):
            kind = const.NAME_TYPE_MASTER
        else:
            kind = type_hint or const.NAME_TYPE_CALIBRATED  # processed")

        # calib/sci
        def _calib_type(stem: str):
            lower = stem.lower()
            for base in (const.NAME_TYPE_BIAS, const.NAME_TYPE_DARK, const.NAME_TYPE_FLAT):
                if base in lower:
                    return f"{base}{const.NAME_TYPE_SIGMA_SUFFIX if 'sig' in lower else ''}"
            return const.NAME_TYPE_SCIENCE

        exposure_type = _calib_type(stem)

        # image_qa.image_type; a master carries its own exposure_type, sigma frames included
        # any science image can be a difference, so it is read off the stem suffix and takes precedence
        core = stem
        for plane_suffix in ("_cat", "_weight") + AUXILIARY_FILE_SUFFIXES:
            if core.endswith(plane_suffix):
                core = core[: -len(plane_suffix)]
                break
        if kind == const.NAME_TYPE_MASTER:
            image_type = exposure_type
        elif core.endswith(f"_{const.IMAGE_TYPE_DIFF}"):
            image_type = const.IMAGE_TYPE_DIFF  # subtracted")
        elif "coadd" in stem:
            # the white product is a coadd whose filter token is the white filter
            white = const.WHITE_FILTER in stem.split("_")
            image_type = const.IMAGE_TYPE_WHITE if white else const.IMAGE_TYPE_COADD
        else:
            image_type = const.IMAGE_TYPE_SINGLE

        # image/weight/cat/mask
        if stem.endswith("_cat"):
            product_type = const.NAME_TYPE_CATALOG
        elif stem.endswith("_weight"):
            product_type = const.NAME_TYPE_WEIGHT
        elif stem.endswith(AUXILIARY_FILE_SUFFIXES):
            # without this, masks beside the frames they describe parse as science images
            product_type = const.NAME_TYPE_MASK
        else:
            product_type = const.NAME_TYPE_IMAGE

        return NameType(kind, exposure_type, image_type, product_type)

    # @property
    # def types_str(self):
    #     """Return the type as a string."""
    #     if self._single:
    #         return "_".join(self.types)
    #     else:
    #         return ["_".join([t for t in types if t]) for types in self.types]

    def __getattr__(self, name):
        prop = getattr(type(self), name, None)
        if isinstance(prop, property):
            # prevent AttributeError hiding camserial mismatch error message
            return prop.fget(self)

        # syntactic sugar
        if name.endswith("_to_string"):
            base = name[:-10]
            val = getattr(self, base)
            if isinstance(val, list):
                # return joined type names
                if len(val) > 1:
                    return ["_".join([t for t in types if t]) for types in val]
                else:
                    return "_".join(val)

        if name.endswith("_collapse") or name.endswith("_squeeze") or name.endswith("_compact"):
            if name.endswith("_collapse"):
                base = name[:-9]
            else:
                base = name[:-8]
            val = getattr(self, base)
            if isinstance(val, list):
                return collapse(val)
            if isinstance(val, dict):
                return {k: collapse(v) for k, v in val.items() if isinstance(v, list)}
            else:
                return val

        raise AttributeError(f"{self.__class__.__name__!s} has no attribute {name!r}")

    # @property
    # def nightdate(self):
    #     # works in both modes
    #     if isinstance(self.date, list):
    #         return [subtract_half_day(dt) for dt in self.date]
    #     return subtract_half_day(self.date)

    @property
    def datetime(self):
        # if list-mode, this concatenates elementwise
        if self.hms:
            if isinstance(self.date, list):
                return [d + "_" + h if h else None for d, h in zip(self.date, self.hms)]
            return self.date + "_" + self.hms
        else:
            raise ValueError("Unable to construct datetime: HMS unavailable")

    @property
    def n_binning(self):
        key = const.HEADER_KEY_MAP["n_binning"]

        # single‐file mode
        if getattr(self, "_single", False):
            # if we already parsed a binning, return it
            if self._n_binning is not None:
                return self._n_binning
            # otherwise read it from the one FITS header
            else:
                return get_header(self.abspath, force_return=True).get(key, None)

        # multi‐file mode: build a list, using header only where needed
        nbins = []
        for nb, p in zip(self._n_binning, self.abspath):
            if nb is not None:
                nbins.append(nb)
            else:
                nbins.append(get_header(p, force_return=True).get(key, None))

        return nbins

    @n_binning.setter
    def n_binning(self, value):
        if getattr(self, "_single", False):
            self._n_binning = value
        else:
            self._n_binning = [value] * len(self._n_binning)

    @property
    def gain(self):
        """
        Returns parsed _gain when available (e.g. from masterframe basename), else from header.
        """
        if (self._single and self._gain is not None) or (not self._single and all(g is not None for g in self._gain)):
            return self._gain

        registered = getattr(self, "_registered_gain", None)
        if getattr(self, "_single", False):
            return get_gain(self.abspath, registered)
        else:
            return [get_gain(p, g) for p, g in zip(self.abspath, registered or [None] * len(self.abspath))]

    @gain.setter
    def gain(self, value):
        if getattr(self, "_single", False):
            self._gain = value
        else:
            self._gain = [value] * len(self._gain)

    @property
    def camera(self):
        """
        Returns parsed _camera when available, else from cam_tracker.
        """
        if (self._single and self._camera is not None) or (
            not self._single and all(c is not None for c in self._camera)
        ):
            return self._camera

        # mind the remote date offset. date = nightdate + 1
        # use nightdate
        if getattr(self, "_single", False):
            return format_camera(get_camera_serial(unit=int(self.unit[3:]), query_date=self.nightdate))
        else:
            return [
                format_camera(get_camera_serial(unit=int(u[3:]), query_date=d))
                for u, d in zip(self.unit, self.nightdate)
            ]

    @camera.setter
    def camera(self, value):
        if getattr(self, "_single", False):
            self._camera = value
        else:
            self._camera = [value] * len(self._camera)

    @property
    def pixscale(self):
        if getattr(self, "_single", False):
            return self.n_binning * const.PIXSCALE
        else:
            return [nbin * const.PIXSCALE for nbin in self.n_binning]

    @property
    def raw_basename(self):
        def make(unit, date, hms, obj, filte, nbin, exptime):
            count = "*"
            return f"{unit}_{date}_{hms}_{obj}_{filte}_{format_binning(nbin)}_{format_exptime(exptime, type='raw')}_{count}.fits"

        if getattr(self, "_single", False):
            return make(self.unit, self.date, self.hms, self.obj, self.filter, self.n_binning, self.exptime)

        return [
            make(unit, date, hms, obj, filte, nbin, exptime)
            for unit, date, hms, obj, filte, nbin, exptime in zip(
                self.unit, self.date, self.hms, self.obj, self.filter, self.n_binning, self.exptime
            )
        ]

    @staticmethod
    def _parse_raw(parts, defer_db=False, unified_filename=None):
        """only TCSpy has support for underscore-containing object names"""

        def _parse_TCSpy_raw(parts):
            unit = parts[0]
            date = parts[1]
            if not len(date) == 8:  # date.isdigit() and
                raise ValueError("date is not 8 digits")
            hms = parts[2]
            obj = "_".join(parts[3:-4])  # for objects containing "_"
            filt = parts[-4]
            if not obj:  # a unified bias or dark name has no filter token
                obj, filt = filt, None
            nb = strip_binning(parts[-3])
            exptime = strip_exptime(parts[-2])
            # parts[-1] is the file numbering. e.g., 0001
            return unit, date, hms, obj, filt, nb, exptime

        def _parse_NINA_raw(parts):
            # NINA
            unit = parts[0]
            typ = parts[1]  # BIAS, DARK, FLAT, LIGHT
            exptime = strip_exptime(parts[-2])
            try:
                nb = strip_binning(parts[-3])
            except:
                nb = None
            filt = parts[-4 if nb else -3]
            hms = parts[-5 if nb else -4].replace("-", "")
            date = parts[-6 if nb else -5].replace("-", "")
            obj = "_".join(parts[2 : -6 if nb else -5])

            return unit, date, hms, obj, filt, nb, exptime

        try:
            # first try TCSpy
            unit, date, hms, obj, filt, nb, exptime = _parse_TCSpy_raw(parts)

        except:
            # don't even try
            # # then try parsable NINA raw filename
            # if parts[1] in ["BIAS", "DARK", "FLAT", "LIGHT"]:
            #     unit, date, hms, obj, filt, nb, exptime = _parse_NINA_raw(parts)

            # # finally resort to DB
            # else:

            if defer_db:
                # caller batches the DB lookups; one round trip for all deferred names
                return None

            file_path = "_".join(parts)
            if not file_path.endswith(".fits"):
                file_path = file_path + ".fits"
            if unified_filename is None:
                from .db import unified_name_from_path

                unified_filename = unified_name_from_path(file_path)
            # print(f"Unified filename: {unified_filename}")

            if unified_filename:
                parts = unified_filename.split("_")

                unit, date, hms, obj, filt, nb, exptime = _parse_TCSpy_raw(parts)
            else:
                # raise ValueError(f"Unified filename not found for {file_path}")
                print(f"Unified filename not found for {file_path}")
                unit, date, hms, obj, filt, nb, exptime, = None, None, None, None, None, None, None  # fmt: skip

        gain = None
        camera = None
        return unit, date, hms, obj, filt, nb, exptime, gain, camera

    @property
    def processed_basename(self):
        def make(obj, filte, unit, date, hms, exptime):
            return f"{obj}_{filte}_{unit}_{date}_{hms}_{format_exptime(exptime, type='processed')}.fits"

        if getattr(self, "_single", False):
            return make(self.obj, self.filter, self.unit, self.date, self.hms, self.exptime)

        return [
            make(obj, filte, unit, date, hms, exptime)
            for obj, filte, unit, date, hms, exptime in zip(
                self.obj, self.filter, self.unit, self.date, self.hms, self.exptime
            )
        ]

    @staticmethod
    def _parse_processed(parts):
        # we don’t have binning in processed names, so you can either
        # leave it None or derive from header later:
        nb = None
        gain = None
        camera = None

        # gpPy-GPU files. Only Name Handling is supported, not full path.
        if parts[0] == "calib":
            unit = parts[1]
            obj = parts[2]
            date = parts[3]
            hms = parts[4]
            filt = parts[5]
            exptime = strip_exptime(parts[6].replace(".com", ""))

        # Py7DT files
        else:
            # offset in case obj contains "_"
            def parse_with_offset(parts, offset):
                obj = "_".join(parts[0 : 1 + offset])  # for objects containing "_"
                filt = parts[1 + offset]
                unit = parts[2 + offset]
                date = parts[3 + offset]
                hms = parts[4 + offset]
                exptime = strip_exptime(parts[5 + offset])
                return unit, date, hms, obj, filt, nb, exptime, gain, camera

            parsed = None
            for offset in range(0, len(parts)):
                try:
                    parsed = parse_with_offset(parts, offset)
                    if parsed[0].startswith("7DT"):
                        break
                except:
                    continue
            if parsed is None:
                # no unit token (e.g. suffixed multi-epoch coadd names): unit undefined
                k = NameHandler._config_filter_index(parts)
                filt = parts[k] if len(parts) > k else None
                parsed = (None, None, None, "_".join(parts[:k]), filt, nb, None, gain, camera)
            unit, date, hms, obj, filt, nb, exptime, gain, camera = parsed

        return unit, date, hms, obj, filt, nb, exptime, gain, camera

    @staticmethod
    def _parse_preproc_config(parts, is_too=False):
        obj = None
        date = None
        hms = None
        filt = None
        nb = None
        exptime = None
        gain = None
        camera = None

        # nightdate = parts[0]
        unit = parts[1]
        if is_too:
            t = parts.index(const.NAME_TYPE_TOO)
            obj = "_".join(parts[2:t])  # for objects containing "_"
            date = parts[t + 1]
            hms = parts[t + 2]
        return unit, date, hms, obj, filt, nb, exptime, gain, camera

    @staticmethod
    def _parse_sciproc_config(parts, is_too=False):
        unit = None
        date = None
        hms = None
        filt = None
        nb = None
        exptime = None
        gain = None
        camera = None

        k = NameHandler._config_filter_index(parts)
        obj = "_".join(parts[:k])  # for objects containing "_"
        filt = parts[k]
        # nightdate = parts[2]
        if is_too:
            t = parts.index(const.NAME_TYPE_TOO)
            date = parts[t + 1]
            hms = parts[t + 2]
        return unit, date, hms, obj, filt, nb, exptime, gain, camera

    @staticmethod
    def _parse_crossfilter_config(parts):
        obj = "_".join(parts[: NameHandler._config_filter_index(parts)])  # for objects containing "_"
        return None, None, None, obj, const.WHITE_FILTER, None, None, None, None

    # @property
    # def masterframe_basename(self):
    #     """works for mixed calibration file types"""

    #     def make(typ, filte, unit, date, exptime, nbin, gain, camera):
    #         if typ == "bias":
    #             quality = None
    #         elif typ == "dark":
    #             quality = format_exptime(exptime, type=typ)
    #         elif typ == "flat":
    #             quality = filte
    #         elif typ == "science":
    #             quality = [None, format_exptime(exptime, type=typ), filte]
    #         else:
    #             raise ValueError("Invalid type for masterframe_basename")

    #         if not isinstance(quality, list):  # master calib name for raw calib input
    #             infolist = [typ, quality, unit, date, format_binning(nbin), f"gain{gain}", camera]
    #             return "_".join([s for s in infolist if s is not None]) + ".fits"

    #         else:  # master calib name for raw sci input
    #             calib_bundles = []
    #             for typ, q in zip(["bias", "dark", "flat"], quality):
    #                 infolist = [typ, q, unit, date, format_binning(nbin), f"gain{gain}", camera]
    #                 calib_bundles.append("_".join([s for s in infolist if s is not None]) + ".fits")
    #             return tuple(calib_bundles)

    #     if getattr(self, "_single", False):
    #         return make(
    #             self.type[1], self.filter, self.unit, self.date, self.exptime, self.n_binning, self.gain, self.camera
    #         )

    #     return [
    #         make(typ[1], filte, unit, date, exptime, nbin, gain, camera)
    #         for typ, filte, unit, date, exptime, nbin, gain, camera in zip(
    #             self.type, self.filter, self.unit, self.date, self.exptime, self.n_binning, self.gain, self.camera
    #         )
    #     ]

    @staticmethod
    def _format_masterframe(typ, quality, unit, date, nbin, gain, camera):
        """
        Builds a string of the form
        "<typ>_<quality>_<unit>_<date>_<bin>_gain<gain>_<camera>.fits",
        skipping any None fields.

        **Note**: date is nightdate + 1, not self.date, which usually is
        nightdate + 1 but can be the same as the nightdate.
        """
        bin_str = format_binning(nbin)
        gain_str = f"gain{gain}"
        parts = [typ, quality, unit, date, bin_str, gain_str, camera]
        return "_".join([p for p in parts if p is not None]) + ".fits"

    # def mbias_basename(self, unit, date, nbin, gain, camera):
    #     # quality = None
    #     # return self._format_masterframe("bias", quality, unit, date, nbin, gain, camera)
    #     if getattr(self, "_single", False):
    #         return self._format_masterframe("bias", None, self.unit, self.date, self.n_binning, self.gain, self.camera)
    #     else:
    #         return [
    #             self._format_masterframe("bias", None, unit, date, nbin, gain, camera)
    #             for unit, date, nbin, gain, camera in zip(self.unit, self.date, self.n_binning, self.gain, self.camera)
    #         ]

    # def mdark_basename(self, exptime, unit, date, nbin, gain, camera):
    #     # quality = format_exptime(exptime, type="dark")
    #     # return self._format_masterframe("dark", quality, unit, date, nbin, gain, camera)
    #     if getattr(self, "_single", False):
    #         quality = format_exptime(self.exptime, type="dark")
    #         return self._format_masterframe(
    #             "dark", quality, self.unit, self.date, self.n_binning, self.gain, self.camera
    #         )
    #     else:
    #         return [
    #             self._format_masterframe("dark", format_exptime(exptime, type="dark"), unit, date, nbin, gain, camera)
    #             for exptime, unit, date, nbin, gain, camera in zip(
    #                 self.exptime, self.unit, self.date, self.n_binning, self.gain, self.camera
    #             )
    #         ]

    # def mflat_basename(self, filte, unit, date, nbin, gain, camera):
    #     # quality = filte
    #     # return self._format_masterframe("flat", quality, unit, date, nbin, gain, camera)
    #     if getattr(self, "_single", False):
    #         return self._format_masterframe(
    #             "flat", self.filter, self.unit, self.date, self.n_binning, self.gain, self.camera
    #         )
    #     else:
    #         return [
    #             self._format_masterframe("flat", filter, unit, date, nbin, gain, camera)
    #             for filter, unit, date, nbin, gain, camera in zip(
    #                 self.filter, self.unit, self.date, self.n_binning, self.gain, self.camera
    #             )
    #         ]

    # def _make_science_basename(self, filte, exptime, unit, date, nbin, gain, camera):
    #     bias_name = self.mbias_basename(unit, date, nbin, gain, camera)
    #     dark_name = self.mdark_basename(exptime, unit, date, nbin, gain, camera)
    #     flat_name = self.mflat_basename(filte, unit, date, nbin, gain, camera)
    #     return (bias_name, dark_name, flat_name)

    @property
    def mbias_basename(self):
        """use nightdate + 1 instead of date, which can be either nightdate or nightdate + 1"""
        if getattr(self, "_single", False):
            return self._format_masterframe(
                const.CALIB_TYPE_BIAS,
                None,
                self.unit,
                add_a_day(self.nightdate),
                self.n_binning,
                self.gain,
                self.camera,
            )
        else:
            return [
                self._format_masterframe(const.CALIB_TYPE_BIAS, None, unit, add_a_day(nightdate), nbin, gain, camera)
                for unit, nightdate, nbin, gain, camera in zip(
                    self.unit, self.nightdate, self.n_binning, self.gain, self.camera
                )
            ]

    @property
    def mdark_basename(self):
        if getattr(self, "_single", False):
            quality = format_exptime(self.exptime, type="dark")
            return self._format_masterframe(
                const.CALIB_TYPE_DARK,
                quality,
                self.unit,
                add_a_day(self.nightdate),
                self.n_binning,
                self.gain,
                self.camera,
            )
        else:
            return [
                self._format_masterframe(
                    const.CALIB_TYPE_DARK,
                    format_exptime(exptime, type="dark"),
                    unit,
                    add_a_day(nightdate),
                    nbin,
                    gain,
                    camera,
                )
                for exptime, unit, nightdate, nbin, gain, camera in zip(
                    self.exptime, self.unit, self.nightdate, self.n_binning, self.gain, self.camera
                )
            ]

    @property
    def mflat_basename(self):
        if getattr(self, "_single", False):
            return self._format_masterframe(
                const.CALIB_TYPE_FLAT,
                self.filter,
                self.unit,
                add_a_day(self.nightdate),
                self.n_binning,
                self.gain,
                self.camera,
            )
        else:
            return [
                self._format_masterframe(const.CALIB_TYPE_FLAT, filter, unit, add_a_day(nightdate), nbin, gain, camera)
                for filter, unit, nightdate, nbin, gain, camera in zip(
                    self.filter, self.unit, self.nightdate, self.n_binning, self.gain, self.camera
                )
            ]

    # Update: add m????sig_basename in getattr

    def _make_science_triplet(self, index=None):
        if getattr(self, "_single", False):
            return (self.mbias_basename, self.mdark_basename, self.mflat_basename)
        else:
            return (self.mbias_basename[index], self.mdark_basename[index], self.mflat_basename[index])

    @property
    def masterframe_basename(self):
        """sigma images can be input, but the output will be regular bias dark flat."""

        def _dispatch_for_index(i):
            typ = self.type[i].exposure_type  # 'bias', 'biassig', 'dark', 'darksig', ...
            if const.NAME_TYPE_BIAS in typ:
                return self.mbias_basename[i]
            elif const.NAME_TYPE_DARK in typ:
                return self.mdark_basename[i]
            elif const.NAME_TYPE_FLAT in typ:
                return self.mflat_basename[i]
            elif typ == const.NAME_TYPE_SCIENCE:
                return self._make_science_triplet(index=i)
            else:
                raise ValueError(f"Invalid type '{typ}'")

        if getattr(self, "_single", False):
            typ = self.type.exposure_type
            if const.NAME_TYPE_BIAS in typ:
                return self.mbias_basename
            elif const.NAME_TYPE_DARK in typ:
                return self.mdark_basename
            elif const.NAME_TYPE_FLAT in typ:
                return self.mflat_basename
            elif typ == const.NAME_TYPE_SCIENCE:
                return self._make_science_triplet()
            else:
                raise ValueError(f"Invalid type '{typ}'")

        return [_dispatch_for_index(i) for i in range(len(self.type))]

    # @property
    # def masterframe_basename(self):
    #     """
    #     For science frames, returns a tuple of (mbias, mdark, mflat).
    #     """

    #     def make(typ, filte, unit, date, exptime, nbin, gain, camera):
    #         if typ == "bias":
    #             return self.mbias_basename(unit, date, nbin, gain, camera)
    #         elif typ == "dark":
    #             return self.mdark_basename(exptime, unit, date, nbin, gain, camera)
    #         elif typ == "flat":
    #             return self.mflat_basename(filte, unit, date, nbin, gain, camera)
    #         elif typ == "science":
    #             # science => return (bias, dark, flat)
    #             return self._make_science_basename(filte, exptime, unit, date, nbin, gain, camera)
    #         else:
    #             raise ValueError(f"Invalid type '{typ}' for masterframe_basename")

    #     if getattr(self, "_single", False):
    #         return make(self.type[1], self.filter, self.unit, self.date, self.exptime, self.n_binning, self.gain, self.camera)
    #     else:
    #         results = []
    #         for typ, filte, unit, date, exptime, nbin, gain, camera in zip(
    #             self.type, self.filter, self.unit, self.date, self.exptime, self.n_binning, self.gain, self.camera
    #         ):
    #             results.append(make(typ[1], filte, unit, date, exptime, nbin, gain, camera))
    #         return results

    @staticmethod
    def _parse_master(parts):
        # returns (unit, date, hms, obj, filter, n_binning, exptime)
        obj = parts[0]
        if obj.startswith(const.NAME_TYPE_BIAS):  # bias
            offset = 1
        else:  # dark, flat
            offset = 0
        if len(parts) < 7 - offset:
            raise ValueError(f"Unidentified number of underscore-delimited masterframe parts: {len(parts)}")

        exptime = None
        filt = None

        # exptime for mdark, filter for mflat
        if not offset:
            quality = parts[1]
            if obj.startswith("dark") or obj == "bpmask":
                exptime = strip_exptime(quality)
            elif obj.startswith("flat"):
                filt = quality
            else:
                raise ValueError(f"Unexpected object type '{obj}' in masterframe basename")

        unit = parts[2 - offset]
        date = parts[3 - offset]
        nb = strip_binning(parts[4 - offset])
        gain = strip_gain(parts[5 - offset])
        camera = parts[6 - offset]
        hms = None
        return unit, date, hms, obj, filt, nb, exptime, gain, camera

    @staticmethod
    def _parse_stable(parts):
        """rtnmap (5 parts, camera product) or stableflat (7 parts, with filter and unit)."""
        obj = parts[0]
        if obj == const.STABLE_TYPE_RTNMAP and len(parts) == 5:
            filt, unit = None, None
        elif obj == const.STABLE_TYPE_STABLEFLAT and len(parts) == 7:
            filt, unit = parts[1], parts[2]
        else:
            raise ValueError(f"Unidentified stable product name: {'_'.join(parts)}")
        date = parts[-4]
        nb = strip_binning(parts[-3])
        gain = strip_gain(parts[-2])
        camera = parts[-1]
        return unit, date, None, obj, filt, nb, None, gain, camera

    @property
    def conjugate_basename(self):
        """switch between raw and processed (existing) file paths"""
        single = getattr(self, "_single", False)

        # wrap scalar basenames into lists when needed
        raw_list = [self.raw_basename] if single else self.raw_basename
        proc_list = [self.processed_basename] if single else self.processed_basename

        # pick the “other” basename for each entry
        conj_list = [
            proc_bn if typ.kind == const.NAME_TYPE_RAW else raw_bn
            for typ, raw_bn, proc_bn in zip(atleast_1d(self.type), raw_list, proc_list)
        ]

        # unwrap for single-file mode
        return conj_list[0] if single else conj_list

    def to_dict(self, keys=None):
        keys = keys or const.ALL_GROUP_KEYS

        # grab the raw attributes for each key
        values = [getattr(self, key) for key in keys]

        if getattr(self, "_single", False):
            # single-file: zip the keys to their scalar values
            return dict(zip(keys, values))

        # multi-file: each attribute is a list; zip them to rows of dicts
        return [dict(zip(keys, row)) for row in zip(*values)]

    @property
    def config_properties(self):
        config_properties_list = []
        for i, typ in enumerate(atleast_1d(self.type)):

            def at(values, i=i):
                values = atleast_1d(values)  # [] when the property is None, e.g. a dateless coadd config
                return values[i] if i < len(values) else None

            if typ.kind == const.CONFIG_TYPE_SCIENCE:
                config_properties = {
                    "config_type": const.CONFIG_TYPE_SCIENCE,
                    "object": at(self.obj),
                    "filter": at(self.filter),
                    "nightdate": at(self.nightdate),
                }
            elif typ.kind == const.CONFIG_TYPE_PREPROCESS:
                config_properties = {
                    "config_type": const.CONFIG_TYPE_PREPROCESS,
                    "nightdate": at(self.nightdate),
                    "unit": at(self.unit),
                }
            elif typ.kind == const.CONFIG_TYPE_CROSSFILTER:
                config_properties = {
                    "config_type": const.CONFIG_TYPE_CROSSFILTER,
                    "object": at(self.obj),
                    "filter": const.WHITE_FILTER,
                    "nightdate": at(self.nightdate),
                }
            else:
                raise ValueError(f"Invalid config type: {typ.kind}")
            config_properties_list.append(config_properties)
        return config_properties_list[0] if self._single else config_properties_list

    @property
    def groupname(self):
        obs_params = self.to_dict()
        if isinstance(obs_params, list):
            raise ValueError("NameHandler.groupname is only supported for a single file input")

        return f"{self.obj}_{self.filter}_{self.nightdate}_{format_exptime(self.exptime, type='processed')}_{format_binning(self.n_binning)}_{format_gain(self.gain)}_{self.camera}"

    def get_grouped_files(self, keys=None):
        """
        Uses ALL_GROUP_KEYS by default, but you can specify other keys
        Output is a dict where keys are tuples of (type, obs_params) and values are lists of file paths.

        e.g.,
        name = NameHandler(flist)
        grouped_files = name.get_grouped_files()
        typ = next(iter(grouped_files))[0][0]
        obs_params = dict(next(iter(grouped_files))[0][1])
        """
        if not isinstance(self.abspath, list):
            if isinstance(self.abspath, str):  # single input case
                key = (self.type, tuple(self.to_dict(keys=keys).items()))
                return {key: [self.abspath]}
            else:
                raise ValueError("Supply a list of file paths to get grouped files")

        # groups = defaultdict(list)
        #     groups[key].append(str(f))
        groups = dict()
        for typ, f, obs_params in zip(self.type, self.abspath, self.to_dict(keys=keys)):
            key = (typ, tuple(obs_params.items()))  # sorted()  # check type to differentiate raw/proc with same params
            # key = tuple(obs_params.items())
            groups.setdefault(key, []).append(str(f))

        return groups

    def pick_type(self, typ):
        """
        Input ex) 'dark', 'master_dark', ('master', 'dark')

        kind:   raw / master / calibrated
        exposure_type: bias / dark / flat / science
        image_type:    single / coadd / diff / white
        product_type:  image / weight / catalog / mask
        """

        # Simpler version
        # if typ in {"master", "raw", "calibrated"}:
        #     index = 0
        # elif typ in {"bias", "dark", "flat", "science"}:
        #     index = 1
        # elif typ in {"single", "coadded"}:
        #     index = 2
        # elif typ in {"difference"}:
        #     index = 3
        # elif typ in {"image", "weight", "catalog"}:
        #     index = 4
        # else:
        #     raise ValueError("Invalid file type for filtering")
        # return collapse([f for f, t in zip(self.input, self.type) if t[index] == typ])

        # 1) Normalize `typ` into a tuple of tokens
        if isinstance(typ, str):
            tokens = tuple(typ.split("_"))
        elif isinstance(typ, (list, tuple)):
            tokens = tuple(typ)
        else:
            raise TypeError("`typ` must be a string, underscore-joined string, or tuple/list of strings")

        # 2) Build a quick lookup: token -> the NameType field it belongs to
        token_to_field: dict[str, str] = {}
        category_map = {
            "kind": {const.NAME_TYPE_MASTER, const.NAME_TYPE_RAW, const.NAME_TYPE_CALIBRATED},
            "exposure_type": {
                const.NAME_TYPE_BIAS,
                const.NAME_TYPE_DARK,
                const.NAME_TYPE_FLAT,
                const.NAME_TYPE_SCIENCE,
                "calib",
                "calibration",
            },
            "image_type": set(const.SCIENCE_IMAGE_TYPES),
            "product_type": {
                const.NAME_TYPE_IMAGE,
                const.NAME_TYPE_WEIGHT,
                const.NAME_TYPE_CATALOG,
                const.NAME_TYPE_MASK,
            },
        }
        for field, nameset in category_map.items():
            for name in nameset:
                token_to_field[name] = field

        calib_types = {const.NAME_TYPE_BIAS, const.NAME_TYPE_DARK, const.NAME_TYPE_FLAT}

        # 3) For each requested token, verify it’s valid and record its field
        requested: list[tuple[str, str]] = []
        for tok in tokens:
            if tok not in token_to_field:
                raise ValueError(f"Unknown type token '{tok}'")
            requested.append((token_to_field[tok], tok))

        # 4) Now filter: keep only those files where all (index,token) match
        matches: list[str] = []
        for i, file in enumerate(self.input):
            types = self.type  # not a list if self._single
            typ = types[i] if isinstance(types, list) else types
            ok = True
            for field, tok in requested:
                value = getattr(typ, field)
                if tok in ("calib", "calibration"):
                    # match any of bias/dark/flat
                    if value not in calib_types:
                        ok = False
                        break
                else:
                    # exact match
                    if value != tok:
                        ok = False
                        break
            if ok:
                matches.append(file)

        return collapse(matches)

    @classmethod
    def parse_params(cls, files, keys=None):
        names = cls(files)
        return names.to_dict(keys=keys)

    @classmethod
    def find_calib_for_sci(
        cls, files: list[str]
    ) -> Tuple[List[str], List[Tuple], Tuple[List[List[str]], List[List[str]], List[List[str]]]]:
        """
        e.g., files = glob("/data/pipeline_reform/obsdata_test/7DT11/2025-01-01_gain2750/*.fits")
        sci_files, associated_calib = NameHandler.find_calib_for_sci(flist)

        Returns
        -------
            sci_files
                list of science image files
            associated_calib
                list of tuples of (bias, dark, flat) that correspond to each
                science image in sci_files.
            unassociated_calib
                tuple of unused calib frames, first grouped by (bias, dark, flat)
                then grouped by BIAS_GROUP_KEYS, DARK_GROUP_KEYS, and FLAT_GROUP_KEYS.
        """

        if not isinstance(files, list):  # or len(files) <= 1:
            raise ValueError("Input must be a list of file paths")

        names = cls(files)

        grouped_files = names.get_grouped_files()

        bias, dark, flat, sci = {}, {}, {}, {}

        for k, v in grouped_files.items():  # k[0] is the file NameType, k[1] is obs_param dict
            if k[0].exposure_type == const.NAME_TYPE_BIAS:
                bias[k] = v
            if k[0].exposure_type == const.NAME_TYPE_DARK:
                dark[k] = v
            if k[0].exposure_type == const.NAME_TYPE_FLAT:
                flat[k] = v
            if k[0].exposure_type == const.NAME_TYPE_SCIENCE:
                sci[k] = v

        sci_files = []
        associated_calib = []
        used_bias_keys = set()
        used_dark_keys = set()
        used_flat_keys = set()

        # Associated calib frames
        for key, val in sci.items():
            key_sci = dict(key[1])  # key is a tuple of (NameType, obs_param)
            sci_files.append(val)

            # Associated calibration collection with group tracking
            on_bias, on_dark, on_flat = [], [], []

            for k, v in bias.items():
                if equal_in_keys(dict(k[1]), key_sci, const.BIAS_GROUP_KEYS):
                    on_bias.extend(v)
                    used_bias_keys.add(k)

            for k, v in dark.items():
                if equal_in_keys(dict(k[1]), key_sci, const.DARK_GROUP_KEYS):
                    on_dark.extend(v)
                    used_dark_keys.add(k)

            for k, v in flat.items():
                if equal_in_keys(dict(k[1]), key_sci, const.FLAT_GROUP_KEYS):
                    on_flat.extend(v)
                    used_flat_keys.add(k)

            associated_calib.append((on_bias, on_dark, on_flat))

        # Unassociated calib frames (not used by any same-night science images)
        unused_bias_keys = [k for k in bias.keys() if k not in used_bias_keys]  # order-preserving
        unused_dark_keys = [k for k in dark.keys() if k not in used_dark_keys]
        unused_flat_keys = [k for k in flat.keys() if k not in used_flat_keys]

        unused_bias_dict = defaultdict(list)
        unused_dark_dict = defaultdict(list)
        unused_flat_dict = defaultdict(list)

        for key_tuple in unused_bias_keys:
            bias_key_dict = dict(key_tuple[1])
            bias_key = tuple({k: v for k, v in bias_key_dict.items() if k in const.BIAS_GROUP_KEYS}.items())
            unused_bias_dict[bias_key].extend(bias[key_tuple])

        for key_tuple in unused_dark_keys:
            dark_key_dict = dict(key_tuple[1])
            dark_key = tuple({k: v for k, v in dark_key_dict.items() if k in const.DARK_GROUP_KEYS}.items())
            unused_dark_dict[dark_key].extend(dark[key_tuple])

        for key_tuple in unused_flat_keys:
            flat_key_dict = dict(key_tuple[1])
            flat_key = tuple({k: v for k, v in flat_key_dict.items() if k in const.FLAT_GROUP_KEYS}.items())
            unused_flat_dict[flat_key].extend(flat[key_tuple])

        grouped_unused_bias = [v for v in unused_bias_dict.values()]
        grouped_unused_dark = [v for v in unused_dark_dict.values()]
        grouped_unused_flat = [v for v in unused_flat_dict.values()]

        unassociated_calib = (grouped_unused_bias, grouped_unused_dark, grouped_unused_flat)

        # off_date_calib = []
        # for key, val in sci.items():
        #     sci_files.append(val)
        #     key_sci = dict(key[1])

        #     # on-date collection
        #     on_date_bias = [
        #         item for k, v in bias.items() if equal_on_keys(dict(k[1]), key_sci, const.BIAS_GROUP_KEYS) for item in v
        #     ]  # get a flattened list, not [[], [], ..., []]

        #     on_date_dark = [
        #         item for k, v in dark.items() if equal_on_keys(dict(k[1]), key_sci, const.DARK_GROUP_KEYS) for item in v
        #     ]

        #     on_date_flat = [
        #         item for k, v in flat.items() if equal_on_keys(dict(k[1]), key_sci, const.FLAT_GROUP_KEYS) for item in v
        #     ]

        #     on_date_calib.append((on_date_bias, on_date_dark, on_date_flat))

        return sci_files, associated_calib, unassociated_calib

    @classmethod
    def calculate_too_time(cls, input_files: list[str]) -> str:
        min_time = "99999999_999999"

        for input_file in input_files:
            datetime_obs = cls(input_file).datetime
            if datetime_obs < min_time:
                min_time = datetime_obs

        # Return as 10-digit string with leading zeros (e.g., "0000000000")
        return min_time
