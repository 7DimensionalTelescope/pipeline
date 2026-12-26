from datetime import date, datetime
from typing import List, Dict, Optional, Any
from typing_extensions import override
from dataclasses import dataclass, asdict
import json
import logging

from .base import BaseDatabase, DatabaseError

from .query_string import *
import os

from astropy.io import fits
import re

from ...utils import atleast_1d, collapse
from ...const import (
    WHITE_FILTER,
    CALIB_TYPE_BIAS,
    CALIB_TYPE_DARK,
    CALIB_TYPE_FLAT,
    IMAGE_TYPE_WHITE,
    IMAGE_TYPE_SINGLE,
    SCIENCE_IMAGE_TYPES,
    IMAGE_GROUP_SCIENCE,
    IMAGE_GROUP_MASTERFRAME,
    NAME_TYPE_MASTER,
)


@dataclass
class ImageQATable:
    """Data class for process_status table records"""

    # Required fields
    id: Optional[int] = None
    process_status_id: Optional[int] = None

    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    image_name: Optional[str] = None
    image_type: Optional[str] = None
    image_group: Optional[str] = None
    image_path: Optional[str] = None
    imageid: Optional[str] = None
    m_epoch: Optional[bool] = None
    pipe_ver: Optional[str] = None

    nightdate: Optional[date] = None
    unit: Optional[str] = None
    filter: Optional[str] = None
    object: Optional[str] = None
    exptime: Optional[float] = None
    n_binning: Optional[int] = None
    gain: Optional[int] = None
    camera: Optional[str] = None

    date_obs: Optional[datetime] = None
    altitude: Optional[float] = None
    azimuth: Optional[float] = None
    ra: Optional[float] = None
    dec: Optional[float] = None

    sanity: Optional[bool] = None
    inspcomm: Optional[str] = None
    rej_proc: Optional[str] = None
    err_msgs: Optional[List[str]] = None
    ppflag: Optional[int] = None

    clipmed: Optional[float] = None
    clipstd: Optional[float] = None
    clipmin: Optional[float] = None
    clipmax: Optional[float] = None
    sigmean: Optional[float] = None
    edgevar: Optional[float] = None
    uniform: Optional[float] = None
    nhotpix: Optional[int] = None
    ntotpix: Optional[int] = None

    seeingmn: Optional[float] = None
    seeingsd: Optional[float] = None
    pa_quad: Optional[float] = None
    pa_align: Optional[float] = None
    isep_q2: Optional[float] = None
    isep_p95: Optional[float] = None
    i_recall: Optional[float] = None
    bin0fwhm: Optional[float] = None
    bin1fwhm: Optional[float] = None
    bin2fwhm: Optional[float] = None
    bin0mad: Optional[float] = None
    bin1mad: Optional[float] = None
    bin2mad: Optional[float] = None
    unmatch: Optional[float] = None
    rsep_rms: Optional[float] = None
    rsep_q2: Optional[float] = None
    rsep_p95: Optional[float] = None
    awincrmn: Optional[float] = None
    ellipmn: Optional[float] = None
    numfrac: Optional[float] = None
    numstar: Optional[int] = None

    zp_5: Optional[float] = None
    ezp_5: Optional[float] = None
    seeing: Optional[float] = None
    peeing: Optional[float] = None
    ellip: Optional[float] = None
    rotang: Optional[float] = None
    skyval: Optional[float] = None
    skysig: Optional[float] = None
    backval: Optional[float] = None
    backsig: Optional[float] = None
    backfrac: Optional[float] = None
    backoff: Optional[float] = None
    backsys: Optional[float] = None
    backpeak: Optional[float] = None
    backpksn: Optional[float] = None
    egainemp: Optional[float] = None
    egainsd: Optional[float] = None
    backscl: Optional[int] = None
    backn: Optional[int] = None
    backref: Optional[str] = None
    ntrailpx: Optional[int] = None
    ntrailim: Optional[int] = None
    zp_auto: Optional[float] = None
    ezp_auto: Optional[float] = None
    ul5_5: Optional[float] = None
    cov_5: Optional[float] = None
    stdnumb: Optional[float] = None

    inf_filt: Optional[str] = None
    inf_dezp: Optional[float] = None
    inf_fil2: Optional[str] = None
    inf_dezf: Optional[float] = None
    pntgdev: Optional[float] = None
    padev: Optional[float] = None
    wsep_q2: Optional[float] = None
    wsep_p95: Optional[float] = None
    nfltraw: Optional[int] = None
    nfltused: Optional[int] = None
    nfltuncf: Optional[int] = None

    # raw level metrics
    shifted: Optional[bool] = None
    shftscr: Optional[float] = None
    sbitc00: Optional[float] = None
    sbitc01: Optional[float] = None
    sbitc02: Optional[float] = None
    sbitc03: Optional[float] = None
    sbitc04: Optional[float] = None
    sbitc05: Optional[float] = None
    sbitc06: Optional[float] = None
    sbitc07: Optional[float] = None
    sbitc08: Optional[float] = None
    sbitc09: Optional[float] = None
    sbitc10: Optional[float] = None
    sbitc11: Optional[float] = None
    sbitc12: Optional[float] = None
    sbitc13: Optional[float] = None
    sbitc14: Optional[float] = None
    sbitc15: Optional[float] = None

    # preprocess cards only a master frame carries (SHIFTED/SHFTSCR are stamped on singles too); the rest is common or science
    MASTERFRAME_COLUMNS = (
        "clipmed",
        "clipstd",
        "clipmin",
        "clipmax",
        "sigmean",
        "edgevar",
        "uniform",
        "nhotpix",
        "ntotpix",
    )

    @classmethod
    def from_row(cls, row: tuple, columns: List[str] = None):

        if columns is None:
            columns = list(cls.__annotations__.keys())
            # If row length doesn't match, we can't proceed without column names
            if len(row) != len(columns):
                raise ValueError(
                    f"Row length ({len(row)}) doesn't match columns length ({len(columns)}). Please provide column names."
                )

        # Get dataclass field names
        dataclass_fields = set(cls.__annotations__.keys())

        # Create a mapping of column names to row values
        row_dict = {}
        for i, col_name in enumerate(columns):
            if i < len(row) and col_name in dataclass_fields:
                row_dict[col_name] = row[i]

        def parse_json_field(value):
            if value and isinstance(value, str):
                try:
                    return json.loads(value)
                except (json.JSONDecodeError, TypeError):
                    return None
            elif value and not isinstance(value, (dict, list)):
                return None
            return value

        # Parse JSON fields
        if "warnings" in row_dict:
            row_dict["warnings"] = parse_json_field(row_dict["warnings"])
        if "errors" in row_dict:
            row_dict["errors"] = parse_json_field(row_dict["errors"])
        if "err_msgs" in row_dict:
            row_dict["err_msgs"] = parse_json_field(row_dict["err_msgs"])

        # Create instance using column names (which match field names)
        return cls(**row_dict)

    def to_dict(self) -> Dict[str, Any]:

        data = asdict(self)

        data = {k: v for k, v in data.items()}

        # Convert JSON fields
        if "warnings" in data and isinstance(data["warnings"], (dict, list)):
            data["warnings"] = json.dumps(data["warnings"])
        if "errors" in data and isinstance(data["errors"], (dict, list)):
            data["errors"] = json.dumps(data["errors"])
        if "err_msgs" in data and isinstance(data["err_msgs"], (dict, list)):
            data["err_msgs"] = json.dumps(data["err_msgs"])
        # "None" is update_data's NULL; create_data leaves it out of an INSERT
        data.update({k: "None" for k in getattr(self, "_undefined", ()) if data[k] is None})

        return data

    @classmethod
    def from_file(cls, file: str, process_status_id: int = None):
        from ...path.name import NameHandler  # deferred: path.db imports this package

        cls = cls(image_name=os.path.basename(file.replace(".fits", "")), process_status_id=process_status_id)

        cls.image_path = file

        header = fits.getheader(file)

        keys = [
            key for key in cls.__annotations__ if key != "inspcomm"
        ]  # a sanity-with-INSPCOMM record comes only from set_inspection

        cls._undefined = set()
        for key in keys:
            possible_keys = [key.replace("_", "-").upper(), key.upper()]
            for header_key in possible_keys:
                if key == "unit":
                    header_key = "TELESCOP"
                if header_key in header:
                    setattr(cls, key, header[header_key])
                    if header[header_key] is None and key not in ("m_epoch", "sanity", "nightdate"):
                        cls._undefined.add(key)  # a card without a value: to_dict sends NULL for it

        if "IMAGETYP" not in header and NameHandler(file).type.kind == NAME_TYPE_MASTER:
            imagetyp = NameHandler(file).type.image_type  # old master darks (1.7.5, 1.10.43) carry no IMAGETYP card
        else:
            imagetyp = header["IMAGETYP"]

        if imagetyp == "LIGHT":
            if str(header.get("FILTER", "")).lower() == WHITE_FILTER:
                cls.image_type = IMAGE_TYPE_WHITE
            else:
                # no fallback on purpose: a wrong image_type is silent corruption, and from_file already
                # fails fast on a missing IMAGEID, so an unresolvable name must stop the registration too
                cls.image_type = collapse(atleast_1d(NameHandler(file).type), force=True).image_type

            cls.image_group = IMAGE_GROUP_SCIENCE
        else:
            cls.image_type = imagetyp.lower()
            cls.image_group = IMAGE_GROUP_MASTERFRAME

        if cls.image_type != IMAGE_TYPE_WHITE:  # a white spans units: no one camera
            name = NameHandler(file)
            cls.n_binning, cls.camera = name.n_binning, name.camera
            cls.unit = name.unit or cls.unit  # path precedence in case of disagreement
            # GAIN is the gain mode only on singles and masters; an old coadd's is SWarp's effective gain
            cls.gain = (
                name.gain if cls.image_type == IMAGE_TYPE_SINGLE or cls.image_group == IMAGE_GROUP_MASTERFRAME else None
            )

        # multi-epoch coadds live in COADD_DIR/{obj}/{filter}/ -- dateless by design
        m = re.search(r"/\d{4}-\d{2}-\d{2}/", file)
        cls.nightdate = m.group(0).replace("/", "") if m else None

        # Every image the pipeline writes is stamped by add_image_id, so a missing card means
        # the writer skipped it. Refuse the record rather than let update_data keep the id of
        # the version this file replaced: a dependency resolved through that id would look
        # healthy while pointing at pixels that no longer exist.
        if not str(cls.imageid or "").strip():
            raise ValueError(f"No IMAGEID in the header of {file}; refusing to register an image with no identity")

        return cls


class ImageQA(BaseDatabase):
    """Database class for managing image_qa records"""

    def __init__(self, db_params: Optional[Dict[str, Any]] = None, logger=None):
        """Initialize with database parameters"""
        self._table_name = "image_qa"
        self._pyTable = ImageQATable
        self.logger = logger or logging.getLogger(__name__)
        super().__init__(db_params)

    @property
    def table_name(self):
        return self._table_name

    @property
    def pyTable(self):
        return self._pyTable

    @override
    def _find_existing_id(self, data: Dict[str, Any]) -> Optional[int]:
        """One row per image name: a re-registered image takes its row over, path and process included; a second row for one name is erroneous data and stops the registration."""
        name = data.get("image_name")
        if not name:
            return None
        rows, _ = self.execute_query(
            f"SELECT id, image_path FROM {self.table_name} WHERE image_name = %(name)s ORDER BY id",
            {"name": name},
            return_columns=True,
        )
        if not rows:
            return None
        if len(rows) > 1:
            raise DatabaseError(
                f"{name} has {len(rows)} image_qa rows (ids {[i for i, _ in rows]}); one row per image name is the rule, resolve the duplicates first"
            )
        ((existing_id, existing_path),) = rows
        path = data.get("image_path")
        if path and existing_path and existing_path != path:
            self.logger.info(f"{name} moved on disk; its row {existing_id} now points to {path} (was {existing_path})")
        return existing_id

    @override
    def update_data(self, target_id: int, **kwargs):
        """New IMAGEID: reset the row to the record, inspcomm kept; otherwise skip-None update."""
        if kwargs.get("sanity") is True and kwargs.get("rej_proc") is None:
            kwargs["rej_proc"] = "None"
        imageid = kwargs.get("imageid")
        if not imageid:
            return super().update_data(target_id, **kwargs)
        rows = self.execute_query(
            f"SELECT imageid, inspcomm FROM {self.table_name} WHERE id = %(id)s", {"id": target_id}
        )
        if not rows or rows[0][0] == imageid:
            return super().update_data(target_id, **kwargs)
        ((stored_imageid, inspcomm),) = rows
        kept = {"id", "image_name", "created_at", "updated_at", "inspcomm"}
        if inspcomm is not None:
            kept.add("sanity")
        reset = {k: kwargs.get(k) for k in self.pyTable.__annotations__ if k not in kept}
        if reset["m_epoch"] is None:
            reset["m_epoch"] = False
        reset = {k: "None" if v is None and k != "process_status_id" else v for k, v in reset.items()}
        self.logger.debug(f"{kwargs.get('image_name')}: IMAGEID {stored_imageid} -> {imageid}; row {target_id} reset")
        return super().update_data(target_id, **reset)

    def assert_writable(self) -> None:
        """PermissionError before any disk write when the role lacks UPDATE or INSERT on the table."""
        granted = self.execute_query(
            "SELECT has_table_privilege(%(t)s, 'UPDATE') AND has_table_privilege(%(t)s, 'INSERT')",
            {"t": self.table_name},
        )
        if not granted or not granted[0][0]:
            raise PermissionError(f"{self.table_name}: no UPDATE/INSERT privilege for this role; nothing written")

    def set_inspection(
        self, image_name: str, sanity: bool, inspcomm: str = None, overwrite: bool = False, image_path: str = None
    ) -> Dict[int, str]:
        """The only writer of a sanity-with-INSPCOMM record: {row id: stored INSPCOMM}; the row at `image_path` wins among same-name twins."""
        from ..inspection import INSPCOMM_COMMENT, INSPCOMM_KEY, resolve_inspcomm

        if not isinstance(sanity, bool):
            raise ValueError(f"set_inspection({image_name}): sanity must be True or False, not {sanity!r}")
        rows = self.execute_query(
            f"SELECT id, image_path, inspcomm FROM {self.table_name} WHERE image_name = %(name)s ORDER BY id",
            {"name": image_name},
        )
        if image_path and any(path == image_path for _, path, _ in rows):
            rows = [row for row in rows if row[1] == image_path]
        stored = {}
        for row_id, _, existing in rows:
            text = (resolve_inspcomm(existing, inspcomm, overwrite) or "").rstrip()
            if not text or text == "None":
                raise ValueError(
                    f"set_inspection({image_name}): an INSPCOMM text is required; it is what puts INSPCOMM on the row"
                )
            fits.Card(INSPCOMM_KEY, text, INSPCOMM_COMMENT)  # astropy refuses what the header could not hold
            BaseDatabase.update_data(self, row_id, sanity=sanity, inspcomm=text)
            stored[row_id] = text
        return stored

    def clear_inspection(self, image_name: str, sanity: bool, image_path: str = None) -> Dict[int, str]:
        """Withdraw a verdict on set_inspection's rows: INSPCOMM NULL, SANITY `sanity`; {row id: previous INSPCOMM}."""
        if not isinstance(sanity, bool):
            raise ValueError(f"clear_inspection({image_name}): sanity must be True or False, not {sanity!r}")
        rows = self.execute_query(
            f"SELECT id, image_path, inspcomm FROM {self.table_name} WHERE image_name = %(name)s ORDER BY id",
            {"name": image_name},
        )
        if image_path and any(path == image_path for _, path, _ in rows):
            rows = [row for row in rows if row[1] == image_path]
        previous = {}
        for row_id, _, existing in rows:
            if existing is None:
                continue
            BaseDatabase.update_data(self, row_id, sanity=sanity, inspcomm="None")  # "None" writes NULL
            previous[row_id] = existing
        return previous

    def inspection_cards(self, files) -> Dict[str, tuple]:
        """{file: (SANITY, INSPCOMM)} for the rows with INSPCOMM among `files`; the row at the file's own path wins among twins."""
        by_name = {}
        for file in atleast_1d(files):
            by_name.setdefault(os.path.basename(file).replace(".fits", ""), []).append(file)
        if not by_name:
            return {}
        rows = self.execute_query(
            f"SELECT image_name, image_path, sanity, inspcomm FROM {self.table_name}"
            " WHERE image_name = ANY(%(names)s) AND inspcomm IS NOT NULL AND sanity IS NOT NULL",
            {"names": list(by_name)},
        )
        inspected = {}
        for name, path, sanity, inspcomm in rows:
            inspected.setdefault(name, []).append((path, sanity, inspcomm))
        result = {}
        for name, twins in inspected.items():
            for file in by_name[name]:
                picked = [t for t in twins if t[0] == file] or (twins if len(twins) == 1 else [])
                if not picked:
                    raise ValueError(
                        f"{name}: {len(twins)} rows with INSPCOMM, none at {file}; the verdict is ambiguous"
                    )
                result[file] = (picked[0][1], picked[0][2])
        return result

    def get_by_process_status_id(self, process_status_id: int) -> List[ImageQATable]:
        """Get all image_qa rows that have the given process_status_id"""
        try:
            query = query_by_params.format(
                table_name=self.table_name, params="process_status_id = %(process_status_id)s"
            )
            params = {"process_status_id": process_status_id}

            rows, columns = self.execute_query(query, params, return_columns=True)

            if not rows or len(rows) == 0:
                return []

            return [self.pyTable.from_row(row, columns=columns) for row in rows]

        except Exception as e:
            raise DatabaseError(f"Failed to read {self.table_name} by process_status_id: {e}")

    def classify_images(self, images, group=IMAGE_GROUP_MASTERFRAME) -> List[str]:

        classified = {}

        if group == IMAGE_GROUP_MASTERFRAME:
            classified[CALIB_TYPE_BIAS] = False
            classified[CALIB_TYPE_DARK] = []
            classified[CALIB_TYPE_FLAT] = []
            for image in images:
                if image.image_type == CALIB_TYPE_BIAS:
                    classified[CALIB_TYPE_BIAS] = True
                elif image.image_type == CALIB_TYPE_DARK:
                    classified[CALIB_TYPE_DARK].append(image.exptime)
                elif image.image_type == CALIB_TYPE_FLAT:
                    classified[CALIB_TYPE_FLAT].append(image.filter)

        elif group == IMAGE_GROUP_SCIENCE:
            for image in images:
                if image.image_type in SCIENCE_IMAGE_TYPES:
                    classified.setdefault(image.object, [])
                    if image.filter not in classified[image.object]:
                        classified[image.object].append(image.filter)

        return classified
