from __future__ import annotations
import os
from glob import glob
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Union, List, Tuple
from functools import cached_property
import numpy as np
from dataclasses import dataclass, replace as dc_replaces

from .. import const
from ..errors import PathHandlerError
from ..utils.tile import find_ris_tile
from ..utils import add_suffix, swap_ext, collapse, atleast_1d

from .name import NameHandler
from .utils import find_raw_path, format_exptime, mean_datetime, add_a_day, format_camera
from .utils import broadcast_join_pure as bjoin
from .mixin import AutoMkdirMixin, AutoCollapseMixin
from .const import (
    ASTRM_DIRNAME,
    DIFFIM_DIRNAME,
    FIGURES_DIRNAME,
    IMCOADD_DIRNAME,
    IMCOADD_TMP_DIRNAME,
    IMSUBTRACT_TMP_DIRNAME,
    MULTI_EPOCH_DIRNAME,
    PHOTOMETRY_DIRNAME,
    TMP_DIRNAME,
    SINGLES_DIRNAME,
    DAILY_COADD_DIRNAME,
    RTNMAP_DIRNAME,
    STABLE_FLAT_DIRNAME,
)

if TYPE_CHECKING:
    from astropy.io.fits import Header


@dataclass(frozen=True, slots=True)
class PathHandlerSettings:
    """Single source of truth. Do not mutate it"""

    working_dir: str | Path | None = None
    is_pipeline: bool = True  # vectorized is_pipeline has been deprecated
    is_too: bool = False
    is_multi_epoch: bool = False
    config_file: str | Path | None = None
    config_suffix: str | None = None  # appended to the auto-generated config stem
    factory_scratch: str | None = None  # local root replacing FACTORY_DIR for multi-epoch factories
    config_type: str | None = None


@dataclass
class TopDirs:
    """
    Determined by night and PathHandlerSettings only.
    ToO variants are handled too.

    Fields are ``None`` when the disk root cannot be propagated from the input
    (e.g. calibrated/master inputs in user mode have no system-wide
    ``processed``/``factory`` root; the file's own location is the truth).
    """

    processed: str | None
    factory: str | None
    masterframe: str | None


# Check MRO: PathHandler.mro()
# CAVEAT: __getattribute__ order is inverse MRO, because of the super() chain.
#         Here, AutoMkdirMixin's super() allows AutoCollapseMixin to run first.
#         Collapse first if collapsible, then generate the path or paths.
class PathHandler(AutoMkdirMixin, AutoCollapseMixin):
    """
    A comprehensive path handler for 7DT pipeline.
    It defines source and destination file paths in all stages of the pipeline
    for the given input images, their related paths, reference directores and
    files, and related products like the weight images and photometric catalogs.

    It enables access to all attributes to NameHandler properties with optimized
    caching and lazy initialization. It also provides convenient syntactic sugar
    such as `output_dir_to_string`, `output_dir_to_path`, etc.

    Currently lacks masterframe, config support
    """

    def __init__(
        self,
        input: Union[str, Path, list[str | Path]] = None,
        *,
        working_dir=None,
        is_pipeline=True,  # too many features assume it's True; default False is impractical.
        # especially weight_map_input, get_bpmask, and photometry.*_catalog are subtle points
        # But user-facing APIs should use is_pipeline=False. e.g., user_config, DataReduction, etc.
        is_too=False,
        is_multi_epoch=False,
        config_file: str | Path | None = None,
        config_suffix: str | None = None,
        factory_scratch: str | None = None,
        config_type: str | None = None,
        top_dirs: TopDirs | None = None,
    ):
        self._name_cache = {}  # Cache for NameHandler properties
        self._file_indep_initialized = False
        self._file_dep_initialized = False
        self._config = None  # unused
        self._input_files: list[str] = None
        self._resolved_files: list[str] = []
        self._top_dirs: list[TopDirs] = []  # populated by select_output_dir when input exists

        # resolve relative config_file to abspath, mirroring input-file handling below
        if config_file is not None:
            config_file = os.fspath(config_file)
            if working_dir and not os.path.isabs(config_file):
                config_file = os.path.join(working_dir, config_file)
            config_file = os.path.abspath(config_file)

        # preserve input parameters for later use; don't access them inside PathHandler
        self.settings = PathHandlerSettings(
            working_dir=working_dir,
            is_pipeline=is_pipeline,
            is_too=is_too,
            is_multi_epoch=is_multi_epoch,
            config_file=config_file,
            config_suffix=config_suffix,
            factory_scratch=factory_scratch,
            config_type=config_type,
        )
        # When provided, every input file shares this TopDirs (skips per-file dispatch).
        self._user_top_dirs = top_dirs

        self._handle_input(input, is_too=is_too, working_dir=working_dir)

        self.define_file_independent_paths()

        if not self._file_dep_initialized and self._input_files:
            self.select_output_dir()
            if self.settings.config_type == const.CONFIG_TYPE_CROSSFILTER:
                self.define_crossfilter_paths()
            else:
                self.define_file_dependent_paths()
        elif self._user_top_dirs is not None:
            # No input, but caller pinned the TopDirs explicitly.
            self._top_dirs = [self._user_top_dirs]

    # @classmethod
    # def from_instance(cls, instance: PathHandler, input=None):
    #     return cls(
    #         input=input or instance._input_files,
    #         working_dir=instance._working_dir,
    #         is_pipeline=instance._is_pipeline,
    #         is_too=instance._is_too,
    #     )

    # ---- companion products: one definition per suffix, and nowhere else.
    # The rule is the same for a single, a coadd, a difference and a white image, so each
    # takes the image's own path and needs to know nothing else about it.
    @staticmethod
    def weight_map(image_path: str | list) -> str | list:
        # """Durable per-single weight map: <dir>/weight_maps/<stem>_wmap.fits (RICE inside)."""
        # base = os.path.basename(str(single_path))
        # stem = base[:-5] if base.endswith(".fits") else base
        # return os.path.join(os.path.dirname(str(single_path)), "weight_maps", f"{stem}_wmap.fits")
        return add_suffix(image_path, "weight")

    @staticmethod
    def ivar_map(image_path: str | list) -> str | list:
        """Per-pixel inverse variance of a single before smoothing (imcoadd.dump_unsmoothed_single_weight_map)."""
        return add_suffix(image_path, "ivar")

    @staticmethod
    def egain_map(image_path: str | list) -> str | list:
        """Per-pixel effective gain of a coadd (imcoadd.output_egain_map)."""
        return add_suffix(image_path, "egain")

    @staticmethod
    def footprint(image_path: str | list) -> str | list:
        return add_suffix(image_path, "footprint")

    @staticmethod
    def mask(image_path: str | list) -> str | list:
        return add_suffix(image_path, "mask")

    @staticmethod
    def counts(image_path: str | list) -> str | list:
        return add_suffix(image_path, "counts")

    @staticmethod
    def psfmodel(image_path: str | list) -> str | list:
        return add_suffix(image_path, "psfmodel")

    @staticmethod
    def acf(image_path: str | list) -> str | list:
        """Sky-noise autocorrelation map of a coadd, written by coadd photometry."""
        return add_suffix(image_path, "acf")

    def replace(self, input=None, **setting_overrides) -> PathHandler:
        """A method to create a new PathHandler instance with the same settings but different input files."""
        s = dc_replaces(self.settings, **setting_overrides) if setting_overrides else self.settings
        return type(self)(
            input=self._input_files if input is None else input,
            working_dir=s.working_dir,
            is_pipeline=s.is_pipeline,
            is_too=s.is_too,
            is_multi_epoch=s.is_multi_epoch,
            config_file=s.config_file,
            config_suffix=s.config_suffix,
            factory_scratch=s.factory_scratch,
            config_type=s.config_type,
            top_dirs=self._user_top_dirs,
        )

    @classmethod
    def for_crossfilter(cls, input=None, **kwargs) -> PathHandler:
        return cls(input, config_type=const.CONFIG_TYPE_CROSSFILTER, **kwargs)

    def _handle_input(self, input, is_too=False, working_dir=None):
        """init with obs_parmas and config are ad-hoc. Will be changed to always take filenames"""

        if input is None:
            return
        # elif isinstance(input, list) or isinstance(input, (str, Path)):

        # Normalize input to list
        if isinstance(input, list):
            pass
        elif isinstance(input, (str, Path)):
            input = [input]
        elif isinstance(input, np.ndarray):
            input = list(input)
        else:
            raise ValueError("Invalid PathHandler input type.")

        self._input_files = []
        for img in input:
            img_path = os.fspath(img)
            if working_dir and not os.path.isabs(img_path):
                img_path = os.path.join(working_dir, img_path)
            self._input_files.append(os.path.abspath(img_path))

        if input:
            try:
                self.name = NameHandler(input)
            except Exception as e:
                raise PathHandlerError.ParseError(f"NameHandler failure: not pipeline file.\n{input!r}:\n{e}")

            # all True if the boolean flag is_too is True
            self._is_too_vectorized = [is_too] * len(input) if isinstance(input, list) else [is_too]
            for i, (input_file, typ) in enumerate(zip(self._input_files, atleast_1d(self.name.type))):
                if typ.kind == const.NAME_TYPE_RAW:
                    if "ToO" in input_file:
                        self._is_too_vectorized[i] = True

                if typ.kind == const.NAME_TYPE_CALIBRATED:
                    if const.TOO_PROCESSED_DIR in input_file:
                        self._is_too_vectorized[i] = True

                if typ.is_config:
                    too_roots = tuple(
                        os.path.join(d, "") for d in (const.TOO_PROCESSED_DIR, const.TOO_PROCESSED_DIR_2) if d
                    )
                    if typ.is_too or input_file.startswith(too_roots):
                        self._is_too_vectorized[i] = True

                # TODO: other types are not handled yet

    def __getattr__(self, name):
        """
        Below runs when name is not in __dict__.
        (1) If file-dependent paths have not been built yet, build them.
        (2) Retry the lookup - if the attribute was created by the builder we
            return it; otherwise fall through to the convenience “_to_*” hooks.
        """
        # Check if it's a NameHandler property and cache it
        nh = self.__dict__.get("name", None)
        if nh and hasattr(nh, name):
            value = self._get_cached_namehandler_property(name)
            # __getattr__ bypasses __getattribute__, so collapse explicitly
            return self._apply_conditional_collapse(name, value)

        # Lazy initialization
        # if not self._file_dep_initialized and self._input_files:
        #     self._file_dep_initialized = True  # set the flag first to prevent accidental recursion
        #     try:
        #         self.define_file_dependent_paths()
        #     except Exception:
        #         # roll back if the builder blew up
        #         self._file_dep_initialized = False
        #         raise

        #     if name in self.__dict__:
        #         # Temporarily return uniform list as a scalar
        #         returned_attr = self.__dict__[name]
        #         if isinstance(returned_attr, list):
        #             if all(val == returned_attr[0] for val in returned_attr):
        #                 return returned_attr[0]
        #         return returned_attr

        # Syntactic sugar for vectorized results
        if name.endswith("_to_string"):
            base = name[:-10]
            val = getattr(self, base)
            return self._vectorize_conversion(val, str)

        if name.endswith("_to_path"):
            base = name[:-8]
            val = getattr(self, base)
            return self._vectorize_conversion(val, Path)

        if name.endswith("_collapse") or name.endswith("_squeeze") or name.endswith("_compact"):
            suffix_len = 9 if name.endswith("_collapse") else 8
            base = name[:-suffix_len]
            val = getattr(self, base)
            return collapse(val)

        raise AttributeError(f"{self.__class__.__name__!s} has no attribute {name!r}")

    def _vectorize_conversion(self, val, converter):
        """Apply converter to vectorized values"""
        if isinstance(val, list):
            return [converter(v) if isinstance(v, (Path, str)) else v for v in val]
        elif isinstance(val, (Path, str)):
            return converter(val)
        return val

    # def __repr__(self):
    #     return "\n".join(f"{k}: {v}" for k, v in sorted(self.__dict__.items()) if not k.startswith("_"))

    # def __repr__(self):
    #     lines = []
    #     for k, v in sorted(self.__dict__.items()):
    #         if not k.startswith("_"):
    #             try:
    #                 v = collapse(v)
    #             except:
    #                 pass
    #             lines.append(f"{k}: {v}")

    #         # if k.startswith("_") and not k.startswith("__"):
    #         #     public_name = k[1:]
    #         #     # if public_name not in self.__dict__:
    #         #     try:
    #         #         collapsed = collapse(v)
    #         #         lines.append(f"{public_name}: {collapsed}")
    #         #     except Exception:
    #         #         pass  # Skip if collapse fails
    #     return "\n".join(lines)

    # def __repr__(self):
    #     """
    #     Improved __repr__ with cached_property support.
    #     """
    #     lines = []

    #     # public instance attrs
    #     for k, v in sorted(self.__dict__.items()):
    #         if not k.startswith("_"):
    #             lines.append(f"{k}: {collapse(v)}")

    #     cls = type(self)
    #     public = {k for k in self.__dict__ if not k.startswith("_")}
    #     prop_names = set()
    #     cached_names = set()

    #     # read raw descriptors; don't call getattr
    #     for base in cls.__mro__:
    #         for name, obj in base.__dict__.items():
    #             if name.startswith("_"):
    #                 continue
    #             if isinstance(obj, property):
    #                 prop_names.add(name)
    #             elif obj.__class__.__name__ == "cached_property":  # stdlib/Django/Werkzeug lookalike
    #                 cached_names.add(name)

    #     for name in sorted(prop_names - public):
    #         lines.append(f"{name}: <property>")
    #     for name in sorted(cached_names - public):
    #         lines.append(f"{name}: <cached_property>")

    #     return "\n".join(lines)

    def __repr__(self):
        lines = []

        # 1) Public instance attributes (already-realized values)
        for k in sorted(self.__dict__):
            if not k.startswith("_"):
                v = self.__dict__[k]
                try:
                    v = collapse(v)
                except Exception:
                    pass
                lines.append(f"{k}: {v}")

        # 2) Collect property and cached_property names from raw descriptors
        cls = type(self)
        prop_names = set()
        cached_names = set()

        for base in cls.__mro__:
            for name, obj in getattr(base, "__dict__", {}).items():
                if name.startswith("_"):
                    continue
                if isinstance(obj, property):
                    prop_names.add(name)
                else:
                    # Detect stdlib/Django/Werkzeug cached_property by class name, no imports
                    cname = obj.__class__.__name__
                    if cname in ("cached_property", "CachedProperty"):
                        cached_names.add(name)

        public = {k for k in self.__dict__ if not k.startswith("_")}

        # 3) Add properties not already present as public attrs (don’t evaluate)
        for name in sorted(prop_names - public):
            lines.append(f"{name}: <property>")

        # 4) Add cached_properties only if not cached yet; cached ones are already shown
        for name in sorted(cached_names - public):
            lines.append(f"{name}: <cached_property (not cached)>")

        return "\n".join(lines)

    def is_present(self, path):
        """Check if vectorized paths exist"""
        if isinstance(path, list):
            return [Path(p).exists() for p in path]
        else:
            return Path(path).exists()

    @classmethod
    def top_dirs(cls, nightdate: str, settings: PathHandlerSettings | None = None) -> TopDirs:
        """Return the top-level pipeline directories for a given nightdate.

        Centralizes disk dispatch
        """
        settings = settings or PathHandlerSettings()

        # Self-contained user run: everything under working_dir
        if not settings.is_pipeline and settings.working_dir:
            wd = str(settings.working_dir)
            return TopDirs(
                processed=wd,
                factory=os.path.join(wd, TMP_DIRNAME),
                masterframe=wd,
            )

        if nightdate < const.DISK_CHANGE_NIGHTDATE:
            return TopDirs(
                processed=const.TOO_PROCESSED_DIR if settings.is_too else const.PROCESSED_DIR,
                factory=const.TOO_FACTORY_DIR if settings.is_too else const.FACTORY_DIR,
                masterframe=const.MASTER_FRAME_DIR,
            )
        if nightdate < const.DISK_CHANGE_NIGHTDATE_2:
            return TopDirs(
                processed=const.TOO_PROCESSED_DIR_2 if settings.is_too else const.PROCESSED_DIR_2,
                factory=const.TOO_FACTORY_DIR_2 if settings.is_too else const.FACTORY_DIR_2,
                masterframe=const.MASTER_FRAME_DIR_2,
            )
        raise ValueError(
            f"Nightdate cap ({const.DISK_CHANGE_NIGHTDATE_2}) reached for nightdate {nightdate!r}: "
            "consider moving to another disk."
        )

    @classmethod
    def _system_masterframe(cls, nightdate: str) -> str:
        """Disk-dispatched ``MASTER_FRAME_DIR`` for a given nightdate."""
        if nightdate < const.DISK_CHANGE_NIGHTDATE:
            return const.MASTER_FRAME_DIR
        if nightdate < const.DISK_CHANGE_NIGHTDATE_2:
            return const.MASTER_FRAME_DIR_2
        raise ValueError(
            f"Nightdate cap ({const.DISK_CHANGE_NIGHTDATE_2}) reached for nightdate {nightdate!r}: "
            "consider moving to another disk."
        )

    def select_output_dir(self):
        """Per-file ``TopDirs``: propagate what's known from input path + type.

        Reflection layer (no name-derived prediction of output anchors):

        - ``is_pipeline=True`` (any type): unchanged — system-wide globals
          dispatched by nightdate via :meth:`top_dirs`.
        - ``is_pipeline=False`` + raw: ``working_dir`` (else cwd) anchors
          outputs; ``masterframe`` stays system unless a ``working_dir`` was
          given (self-contained run).
        - ``is_pipeline=False`` + calibrated: ``processed``/``factory`` are
          ``None`` — the file's own location is the truth, applied per-file in
          :meth:`define_file_dependent_paths`. ``masterframe`` is kept so
          ``path.preprocess.masterframe`` resolves for processed inputs.
        - ``is_pipeline=False`` + master: all fields ``None``; the file's own
          directory IS the master location.

        Only called when ``_input_files`` is non-empty.
        """
        settings = self.settings
        self._top_dirs = []

        for i, input_file in enumerate(self._input_files):
            if self._user_top_dirs is not None:
                self._top_dirs.append(self._user_top_dirs)
                continue

            if self._get_namehandler_property_at_index("type", i).kind == const.NAME_TYPE_STABLE:
                self._top_dirs.append(TopDirs(processed=None, factory=None, masterframe=None))
                continue

            nightdate = self._get_namehandler_property_at_index("nightdate", i)
            if isinstance(nightdate, list):
                current_nightdate = nightdate[i] if i < len(nightdate) else nightdate[0]
            else:
                current_nightdate = nightdate or date.today().strftime("%Y-%m-%d")

            typ = self._get_namehandler_property_at_index("type", i)

            if settings.is_pipeline and typ.is_config:
                run = dc_replaces(settings, is_too=self._is_too_vectorized[i])
                self._top_dirs.append(self.top_dirs(nightdate, run) if nightdate else TopDirs(None, None, None))
                continue

            if settings.is_pipeline:
                self._top_dirs.append(self.top_dirs(current_nightdate, settings))
                continue

            # User mode dispatch
            # Masterframe disk: system unless caller pinned working_dir (self-contained)
            mf = str(settings.working_dir) if settings.working_dir else self._system_masterframe(current_nightdate)

            if typ.kind == const.NAME_TYPE_RAW:
                anchor = str(settings.working_dir or os.getcwd())
                self._top_dirs.append(
                    TopDirs(
                        processed=anchor,
                        factory=os.path.join(anchor, TMP_DIRNAME),
                        masterframe=mf,
                    )
                )
            elif typ.kind == const.NAME_TYPE_CALIBRATED:
                self._top_dirs.append(TopDirs(processed=None, factory=None, masterframe=mf))
            elif typ.kind == const.NAME_TYPE_MASTER:
                self._top_dirs.append(TopDirs(processed=None, factory=None, masterframe=None))
            else:
                raise ValueError(f"Unrecognized input type for {input_file}: {typ}")

        # Public snapshots for backward compat (also keeps __repr__ verbose).
        # The ``top_dirs=`` constructor parameter is the supported override path;
        # post-init mutations of ``_top_dirs`` will not be reflected here.
        self.output_parent_dir = self._output_parent_dir
        self.factory_parent_dir = self._factory_parent_dir
        self.masterframe_parent_dir = self._masterframe_parent_dir
        self.preproc_output_dir = self._preproc_output_dir

    @property
    def _output_parent_dir(self) -> list[str]:
        return [td.processed for td in self._top_dirs]

    @property
    def _factory_parent_dir(self) -> list[str]:
        return [td.factory for td in self._top_dirs]

    @property
    def _masterframe_parent_dir(self) -> list[str]:
        return [td.masterframe for td in self._top_dirs]

    @property
    def _preproc_output_dir(self) -> list[str | None]:
        """``processed/<nightdate>`` for pipeline runs, ``processed`` otherwise."""
        if not self._input_files:
            if not self._top_dirs:
                return []
            return [self._top_dirs[0].processed]

        result = []
        for i, td in enumerate(self._top_dirs):
            if td.processed is None:
                result.append(None)
            elif self.settings.is_pipeline:
                nightdate = self._get_namehandler_property_at_index("nightdate", i) or date.today().strftime("%Y-%m-%d")
                result.append(os.path.join(td.processed, nightdate))
            else:
                result.append(td.processed)
        return result

    def _get_cached_namehandler_property(self, prop_name: str):
        """
        Get NameHandler property with lazy caching.
        First access fetches from NameHandler and caches it.
        Subsequent accesses return cached value.

        returns singleton list for single-file case
        """
        if prop_name not in self._name_cache:
            if not hasattr(self, "name") or self.name is None:
                return None

            # Get property from NameHandler for the first time
            prop_value = getattr(self.name, prop_name, None)

            # Normalize to list for consistent indexing
            if self._input_files and prop_value is not None:
                if isinstance(prop_value, list):
                    # Ensure list length matches input files
                    if len(prop_value) == 1 and len(self._input_files) > 1:
                        # Single value for multiple files - broadcast
                        self._name_cache[prop_name] = prop_value * len(self._input_files)
                    else:
                        self._name_cache[prop_name] = prop_value
                else:
                    # Single value - broadcast to all files
                    self._name_cache[prop_name] = [prop_value] * len(self._input_files)
            else:
                # No input files or None value
                self._name_cache[prop_name] = prop_value

        return self._name_cache[prop_name]

    def _get_namehandler_property_at_index(self, prop_name: str, index: int):
        """
        Use this instead of direct getattr to ensure proper caching and indexing.
        Get cached NameHandler property value at specific index.
        Can handle single input case
        """
        cached_prop = self._get_cached_namehandler_property(prop_name)

        if cached_prop is None:
            return None
        elif isinstance(cached_prop, list):
            return cached_prop[index] if index < len(cached_prop) else cached_prop[0]
        else:
            return cached_prop

    @property
    def is_pipeline(self):
        return self.settings.is_pipeline

    @property
    def file_dep_initialized(self):
        """Safe from AutoMkdirMixin as it's a bool."""
        return self._file_dep_initialized

    def define_file_independent_paths(self):
        self.ref_sex_dir = os.path.join(const.REF_DIR, "srcExt")

        self.preproc_base_yml = os.path.join(const.REF_DIR, "preproc_base.yml")
        self.preproc_too_override_yml = os.path.join(const.REF_DIR, "preproc_override_ToO.yml")
        self.sciproc_base_yml = os.path.join(const.REF_DIR, "sciproc_base.yml")
        self.sciproc_too_override_yml = os.path.join(const.REF_DIR, "sciproc_override_ToO.yml")
        self.sciproc_multi_epoch_override_yml = os.path.join(const.REF_DIR, "sciproc_override_multiEpoch.yml")
        self.crossfilter_base_yml = os.path.join(const.REF_DIR, "crossfilter_base.yml")

        self.changelog_dir = os.path.join(const.REF_DIR, "InstrumEvent")
        # self.instrum_status_dict = const.INSTRUM_STATUS_DICT

        self._file_indep_initialized = True

    def get_changelog(self, unit=1):
        return os.path.join(self.changelog_dir, f"changelog_unit{unit}.txt")

    @property
    def preproc_config_stem(self) -> str | list[str]:
        """
        sciproc configs use the stem of sciproc_output_yml
        """

        # a survey run (is_too False) gives its ToO-directory frames the survey name
        too_time = (
            NameHandler.calculate_too_time(
                [f for f, is_too in zip(self._input_files, self._is_too_vectorized) if is_too]
            )
            if self.settings.is_too
            else None
        )

        preproc_config_stems = (
            self._preproc_config_stem
            if hasattr(self, "_preproc_config_stem") and self._preproc_config_stem
            else "preproc_config"
        )
        suffixes = [
            f"{obj}_ToO_{too_time}" if is_too and self.settings.is_too else None
            for obj, is_too in zip(atleast_1d(self.name.obj), self._is_too_vectorized)
        ]
        return add_suffix(preproc_config_stems, suffixes)

    @property
    def preproc_output_yml(self) -> str | List[str]:
        return bjoin(self._preproc_output_dir, swap_ext(self.preproc_config_stem, "yml"))

    @property
    def preproc_output_log(self):
        return swap_ext(self.preproc_output_yml, "log")

    @property
    def sciproc_output_yml(self):
        """
        Due to is_too handling, this is no longer truely vectorized. You must
        put in purely non-ToO images or all ToO images at once for too time
        to be correctly defined.
        """
        return self._sciproc_output_yml

    @property
    def _sciproc_output_yml(self):
        # yml_basenames = [
        #     "_".join([obj, filte, unit, date]) + ".yml"
        #     for obj, filte, unit, date in zip(self.name.obj, self.name.filter, self.name.unit, self.name.date)
        # ]

        if self.settings.config_file is not None:
            return self.settings.config_file

        if not self._input_files:
            anchor = str(self.settings.working_dir or os.getcwd())
            return os.path.join(anchor, "sciproc_config.yml")

        # assumes is_too images are all from the same group
        # a survey run (is_too False) gives its ToO-directory frames the survey name
        too_time = (
            NameHandler.calculate_too_time(
                [f for f, is_too in zip(self._input_files, self._is_too_vectorized) if is_too]
            )
            if self.settings.is_too
            else None
        )

        yml_basenames = []
        for i in range(len(self._input_files)):
            obj = self._get_namehandler_property_at_index("obj", i)
            filte = self._get_namehandler_property_at_index("filter", i)
            # unit = self._get_property_at_index("unit", i)
            # date = self._get_property_at_index("date", i)
            nightdate = self._get_namehandler_property_at_index("nightdate", i)
            typ = self._get_namehandler_property_at_index("type", i)
            if typ.is_config:
                yml_basenames.append(self._get_namehandler_property_at_index("stem", i) + ".yml")
                continue

            # a unified bias or dark name has no filter
            target = [obj] if filte is None and typ.kind == const.NAME_TYPE_RAW else [obj, filte]
            stem_keys = target if self.settings.is_multi_epoch else target + [nightdate]
            if self.settings.config_suffix:
                stem_keys = stem_keys + [str(self.settings.config_suffix)]
            yml_stem = "_".join(stem_keys)
            if self._is_too_vectorized[i] and self.settings.is_too:
                yml_basename = f"{yml_stem}_ToO_{too_time}.yml"
            else:
                yml_basename = yml_stem + ".yml"
            yml_basenames.append(yml_basename)

        return bjoin(self._output_dir, yml_basenames)

    @property
    def sciproc_output_log(self):
        return swap_ext(self.sciproc_output_yml, "log")

    @property
    def _sciproc_output_log(self):
        return swap_ext(self._sciproc_output_yml, "log")

    @property
    def output_name(self) -> str:
        """Ensures string. This becomes 'config.node.name' of preproc configs."""

        return collapse(self.preproc_config_stem, raise_error=True)

    def add_fits(self, files: str | Path | list):
        if isinstance(files, list):
            self._input_files = [str(f) for f in files]
        else:
            self._input_files = [files]

    def define_file_dependent_paths(self):
        """Per-file path derivation, dispatched by input type.

        Pipeline mode (any type): unchanged — name-derived layout
        ``<output_parent>/<nightdate>/<obj>/<filter>[/singles]``.

        User mode:
        - raw: outputs anchor at ``_output_parent_dir[i]`` (working_dir or cwd
          from :meth:`select_output_dir`).
        - calibrated: reflect from the input file's own location; if the caller
          set ``working_dir`` explicitly, that overrides.
        - master: only ``_masterframe_dir`` is meaningful (= file's parent);
          all other dirs left ``None`` so accidental access raises downstream.
        """
        self._output_dir = []
        self._factory_dir = []
        self._single_dir = []
        self._preproc_config_stem = []
        self._masterframe_dir = []
        self._figure_dir = []
        self._daily_coadd_dir = []
        self._subtracted_dir = []
        self._coadd_dir = []
        self._metadata_dir = []
        self._resolved_files = []  # Single source of truth for the full path

        output_parents, factory_parents, masterframe_parents, preproc_output_dirs = (
            self._output_parent_dir,
            self._factory_parent_dir,
            self._masterframe_parent_dir,
            self._preproc_output_dir,
        )
        for i in range(len(self._input_files)):
            # Get properties for this specific file
            nightdate = self._get_namehandler_property_at_index("nightdate", i)
            unit = self._get_namehandler_property_at_index("unit", i)
            obj = self._get_namehandler_property_at_index("obj", i)
            filte = self._get_namehandler_property_at_index("filter", i)
            typ = self._get_namehandler_property_at_index("type", i)
            basename = self._get_namehandler_property_at_index("basename", i)
            file_dir = str(Path(self._input_files[i]).absolute().parent)

            # masterframe_dir: name-derived (nightdate+unit) when a parent disk is known;
            # only fall back to the file's own parent for user-mode master inputs, where
            # select_output_dir intentionally leaves masterframe parent unset.
            if masterframe_parents[i] is not None and nightdate is not None and unit is not None:
                self._masterframe_dir.append(os.path.join(masterframe_parents[i], nightdate, unit))
            elif typ.kind == const.NAME_TYPE_MASTER:
                self._masterframe_dir.append(file_dir)
            else:
                self._masterframe_dir.append(None)

            config_stem = "_".join([nightdate, unit]) if nightdate is not None and unit is not None else None
            self._preproc_config_stem.append(config_stem)

            if typ.kind == const.NAME_TYPE_RAW:
                if self.is_pipeline:
                    # Within pipeline processing
                    target = os.path.join(obj, filte or "").rstrip(os.sep)  # a unified bias or dark name has no filter
                    relative_path = os.path.join(nightdate, target)
                    output_dir = os.path.join(output_parents[i], relative_path)

                    self._factory_dir.append(os.path.join(factory_parents[i], relative_path))
                    self._single_dir.append(os.path.join(output_dir, SINGLES_DIRNAME))
                    self._coadd_dir.append(os.path.join(const.COADD_DIR, target))
                    self._metadata_dir.append(os.path.join(output_parents[i], nightdate))
                else:
                    # User mode: anchor at working_dir or cwd (set in select_output_dir)
                    output_dir = output_parents[i]
                    self._factory_dir.append(factory_parents[i])
                    self._single_dir.append(output_dir)
                    self._coadd_dir.append(output_dir)

                self._output_dir.append(output_dir)
                self._daily_coadd_dir.append(os.path.join(output_dir, DAILY_COADD_DIRNAME))
                self._subtracted_dir.append(os.path.join(output_dir, IMSUBTRACT_TMP_DIRNAME))
                self._figure_dir.append(os.path.join(self._output_dir[-1], FIGURES_DIRNAME))
                self._resolved_files.append(self._input_files[i])

            elif typ.kind == const.NAME_TYPE_CALIBRATED:
                if self.is_pipeline:
                    # Pipeline mode unchanged.
                    relative_path = os.path.join(nightdate, obj, filte)
                    night_dir = os.path.join(output_parents[i], relative_path)

                    self._single_dir.append(os.path.join(night_dir, SINGLES_DIRNAME))
                    self._coadd_dir.append(os.path.join(const.COADD_DIR, obj, filte))
                    self._metadata_dir.append(os.path.join(output_parents[i], nightdate))
                    if self.settings.is_multi_epoch:
                        output_dir = self._coadd_dir[-1]
                        factory_root = self.settings.factory_scratch or const.FACTORY_DIR
                        self._factory_dir.append(os.path.join(factory_root, MULTI_EPOCH_DIRNAME, obj, filte))
                    else:
                        output_dir = night_dir
                        self._factory_dir.append(os.path.join(factory_parents[i], relative_path))
                else:
                    # Anchor priority: config_file's dir → working_dir → cwd.
                    if self.settings.config_file:
                        output_dir = os.path.dirname(self.settings.config_file)
                    elif self.settings.working_dir:
                        output_dir = str(self.settings.working_dir)
                    else:
                        output_dir = os.getcwd()
                    self._factory_dir.append(os.path.join(output_dir, TMP_DIRNAME))
                    self._single_dir.append(output_dir)
                    self._coadd_dir.append(output_dir)

                self._output_dir.append(output_dir)
                self._daily_coadd_dir.append(os.path.join(output_dir, DAILY_COADD_DIRNAME))
                self._subtracted_dir.append(os.path.join(output_dir, IMSUBTRACT_TMP_DIRNAME))
                self._figure_dir.append(os.path.join(self._output_dir[-1], FIGURES_DIRNAME))
                self._resolved_files.append(self._input_files[i])

            elif typ.kind == const.NAME_TYPE_MASTER:
                if self.is_pipeline:
                    self._output_dir.append(output_parents[i])
                    self._factory_dir.append(factory_parents[i])
                    self._single_dir.append(output_parents[i])
                else:
                    self._output_dir.append(None)
                    self._factory_dir.append(None)
                    self._single_dir.append(None)
                self._coadd_dir.append(None)
                self._metadata_dir.append(None)
                self._figure_dir.append(None)
                self._daily_coadd_dir.append(None)
                self._subtracted_dir.append(None)
                self._resolved_files.append(os.path.join(self._masterframe_dir[i], basename))
            elif typ.kind == const.NAME_TYPE_STABLE:
                self._output_dir.append(None)
                self._factory_dir.append(None)
                self._single_dir.append(None)
                self._coadd_dir.append(None)
                self._metadata_dir.append(None)
                self._figure_dir.append(None)
                self._daily_coadd_dir.append(None)
                self._subtracted_dir.append(None)
                self._resolved_files.append(self._stable_frame(typ.image_type, unit, basename))
            elif typ.is_config and self.is_pipeline:
                if typ.kind == const.CONFIG_TYPE_PREPROCESS:
                    output_dir = preproc_output_dirs[i]
                    figure_dir = os.path.join(self._masterframe_dir[i], FIGURES_DIRNAME)
                else:
                    output_dir = (
                        os.path.join(output_parents[i], nightdate, obj, filte)
                        if nightdate
                        else os.path.join(const.COADD_DIR, obj, filte)
                    )
                    figure_dir = os.path.join(output_dir, FIGURES_DIRNAME)
                self._output_dir.append(output_dir)
                self._figure_dir.append(figure_dir)
                self._factory_dir.append(None)
                self._single_dir.append(None)
                self._coadd_dir.append(None)
                self._metadata_dir.append(None)
                self._daily_coadd_dir.append(None)
                self._subtracted_dir.append(None)
                resolved = os.path.join(output_dir, basename)
                if os.path.isabs(self.name.input[i]) and self._input_files[i] != resolved:
                    raise ValueError(f"Misplaced config {self._input_files[i]}: predicted {resolved}")
                self._resolved_files.append(resolved)
            else:
                raise ValueError(f"Unrecognized input type for {self._input_files[i]}: {typ}")

        # Public attrs are collapsed
        self.output_dir = collapse(self._output_dir)
        self.factory_dir = collapse(self._factory_dir)
        self.single_dir = collapse(self._single_dir)
        self.figure_dir = collapse(self._figure_dir)
        self.masterframe_dir = collapse(self._masterframe_dir)

        if self._daily_coadd_dir:
            self.daily_coadd_dir = self._daily_coadd_dir
        if self._subtracted_dir:  # unused
            self.subtracted_dir = self._subtracted_dir
        if self._coadd_dir:
            self.coadd_dir = self._coadd_dir
        if self._metadata_dir:
            self.metadata_dir = self._metadata_dir

        self._file_dep_initialized = True

    def define_crossfilter_paths(self):
        output_dir = self.crossfilter.output_dir
        factory_dir = self.crossfilter.factory_dir
        figure_dir = os.path.join(output_dir, FIGURES_DIRNAME)
        count = len(self._input_files)

        self._output_dir = [output_dir] * count
        self._factory_dir = [factory_dir] * count
        self._single_dir = [os.path.dirname(path) for path in self._input_files]
        self._masterframe_dir = [None] * count
        self._figure_dir = [figure_dir] * count
        self._daily_coadd_dir = [self.crossfilter.coadd_dir] * count
        self._subtracted_dir = [None] * count
        self._coadd_dir = [self.crossfilter.coadd_dir] * count
        self._metadata_dir = [None] * count
        self._resolved_files = list(self._input_files)

        self.output_dir = output_dir
        self.factory_dir = factory_dir
        self.single_dir = collapse(self._single_dir)
        self.figure_dir = figure_dir
        self.masterframe_dir = None
        self.daily_coadd_dir = self.crossfilter.coadd_dir
        self.subtracted_dir = None
        self.coadd_dir = self.crossfilter.coadd_dir
        self.metadata_dir = None
        self._file_dep_initialized = True

    # lazy, cached
    @cached_property
    def preprocess(self):
        return PathPreprocess(self, self._config)

    @cached_property
    def astrometry(self):
        return PathAstrometry(self, self._config)

    @cached_property
    def photometry(self):
        return PathPhotometry(self, self._config)

    @cached_property
    def imcoadd(self):
        return PathImcoadd(self, self._config)

    @cached_property
    def crossfilter(self):
        return PathCrossFilter(self)

    @cached_property
    def phot7ds(self):
        return PathPhot7DS(self)

    @cached_property
    def imsubtract(self):
        return PathImsubtract(self, self._config)

    def _raw_dir(self, i, is_too=False):
        unit = self._get_namehandler_property_at_index("unit", i)
        nightdate = self._get_namehandler_property_at_index("nightdate", i)
        n_binning = self._get_namehandler_property_at_index("n_binning", i)
        gain = self._get_namehandler_property_at_index("gain", i)
        root = find_raw_path(unit, nightdate, n_binning, gain, is_too=is_too)
        return root

    @property
    def conjugate(self) -> str | list[str]:
        """
        Can return glob templates, not actual paths.
        Doesn't raise error on unfound; suitable for external users. None or '*' signals nonexistent file(s)
        """
        paths = []
        for i, input in enumerate(self._input_files):
            typ = self._get_namehandler_property_at_index("type", i)
            basename = self._get_namehandler_property_at_index("conjugate_basename", i)

            if typ.kind == const.NAME_TYPE_RAW:
                # original was raw → conjugate is processed
                root = self._single_dir[i]
                paths.append(os.path.join(root, basename))
            elif typ.kind == const.NAME_TYPE_CALIBRATED:
                # original was processed → conjugate is raw
                root = self._raw_dir(i, is_too=self._is_too_vectorized[i])
                paths.append(os.path.join(root, basename))
            else:
                paths.append(input)

        return paths
        # return paths[0] if self._single else paths

    @property
    def raw_images(self):
        """fails if not found. suitable for pipeline"""
        # return [i if "raw" in typ[0] else c for typ, i, c in zip(self.name.type, self._input_files, self.conjugate)]
        paths = []
        for i in range(len(self._input_files)):
            basename = self._get_namehandler_property_at_index("raw_basename", i)
            root = self._raw_dir(i)
            raw_image_template = os.path.join(root, basename)
            globbed = glob(raw_image_template)
            if len(globbed) == 0:
                raise FileNotFoundError(f"No raw image found for {raw_image_template}")
            elif len(globbed) > 1:
                raise FileExistsError(f"Multiple raw images found for {raw_image_template}")
            raw_image = globbed[0]
            paths.append(raw_image)

        return paths

    @property
    def processed_images(self):
        """Best-inferrable processed-image path per input.

        - calibrated, ``is_pipeline=True`` → reconstruct from
          ``<_single_dir[i]>/<processed_basename>`` (handles both stems and
          fully-pathed inputs; matches the input when the file is correctly
          placed in the pipeline tree).
        - calibrated, ``is_pipeline=False`` → the input itself (user mode: the
          input IS the processed image, regardless of where it lives).
        - raw → predicted location ``<_single_dir[i]>/<processed_basename>``;
          raises if the anchor is unknown.
        - master → raises (no processed-image notion).
        """
        return self._processed_images

    @property
    def _processed_images(self):
        paths = []
        for i, input in enumerate(self._input_files):
            typ = self._get_namehandler_property_at_index("type", i)
            if typ.kind == const.NAME_TYPE_CALIBRATED:
                if self.is_pipeline:
                    anchor = self._single_dir[i]
                    basename = self._get_namehandler_property_at_index("processed_basename", i)
                    paths.append(os.path.join(anchor, basename))
                else:
                    paths.append(input)
            elif typ.kind == const.NAME_TYPE_RAW:
                anchor = self._single_dir[i]
                if anchor is None:
                    raise ValueError(
                        f"Cannot derive processed_image for raw input {input!r}: " "output anchor is unknown."
                    )
                basename = self._get_namehandler_property_at_index("processed_basename", i)
                paths.append(os.path.join(anchor, basename))
            elif typ.kind == const.NAME_TYPE_MASTER:
                raise ValueError(f"Master input has no processed_image: {input!r}")
            else:
                raise ValueError(f"Unrecognized input type: {typ}")

        return paths

    @property
    def catalog(self):
        # return add_suffix(self.processed_images, "cat")
        return add_suffix(self._input_files, "cat")

    @property
    def weight(self):
        # return add_suffix(self.processed_images, "weight")
        return PathHandler.weight_map(self._input_files)

    @property
    def obs_params(self):
        return self.name.to_dict()

    def pick_type(self, typ):
        return self.name.pick_type(typ)

    def filter_by(self, attr, val):
        attrs = getattr(self.name, attr)
        return [f for f, a in zip(self._input_files, attrs) if a == val]

    def get_minimum(self, attr):
        attrs = getattr(self.name, attr)
        if isinstance(attrs, list):
            idx = attrs.index(min(attrs))
            return self._input_files[idx]
        else:
            return self._input_files[0]

    # @classmethod
    # def from_grouped_calib(cls, sci_files, on_date_calib):
    #     from collections import Counter

    #     triples = [
    #         (tuple(on_date_bias), tuple(on_date_dark), tuple(on_date_flat))
    #         for flag, on_date_bias, on_date_dark, on_date_flat in on_date_calib
    #         if flag == True
    #     ]
    #     counts = Counter(triples)

    #     result = []
    #     # in ascending order of count
    #     for (bias_files, dark_files, flat_files), cnt in sorted(
    #         counts.items(), key=lambda item: item[1]
    #     ):  # reverse=True
    #         raw_bias = list(bias_files)
    #         raw_dark = list(dark_files)
    #         raw_flat = list(flat_files)
    #         master_bias = PathHandler(raw_bias).preprocess.bias
    #         master_dark = PathHandler(raw_dark).preprocess.dark
    #         master_flat = PathHandler(raw_flat).preprocess.flat

    #         result.append(((raw_bias, raw_dark, raw_flat), (master_bias, master_dark, master_flat)))

    #     return result

    @classmethod
    def take_raw_inventory(
        cls,
        files: list[str],
        lone_calib: bool = True,
        is_too: bool = False,
        is_pipeline: bool = False,
    ):
        return cls.build_preproc_input(
            *NameHandler.find_calib_for_sci(files),
            allow_unassociated_calib=lone_calib,
            is_too=is_too,
            is_pipeline=is_pipeline,
        )

    @classmethod
    def build_preproc_input(
        cls,
        sci_files: List[str],
        associated_calib: Tuple[List[List[str]], List[List[str]], List[List[str]]],
        unassociated_calib: List[str] = None,
        allow_unassociated_calib: bool = True,
        is_too: bool = False,
        is_pipeline: bool = False,
    ):
        """
        Group science files by their associated same-night calibration sets.

        Parameters
        ----------
        sci_files : list
            List of science file identifiers (e.g. file paths), parallel to `associated_calib`.
        associated_calib : list of tuples
            Each element is (bias, dark, flat) that correspond to each
            science image in sci_files.
        unassociated_calib : list of lists of strings
            List of unassociated calib frames, first grouped by (bias, dark, flat)
            then grouped by BIAS_GROUP_KEYS, DARK_GROUP_KEYS, and FLAT_GROUP_KEYS.

        Returns
        -------
        list of 3-tuples
            Each element is structured as
            (
                (raw_bias, raw_dark, raw_flat),
                (master_bias, master_dark, master_flat),
                {
                    (obj, filter, unit, n_binning): ([raw_sci], [processed_sci],
                    (): ([], []),
                    ...
                }
            )
            - For well-associated groups (sorted by increasing group size):
                • raw_* lists are the original bias/dark/flat file paths
                • master_* are the processed calibration frames via `PathHandler(...).preprocess.*`
                • sci_groups is the list of science files sharing that calibration triple
            - For unassociated entries (appended last):
                • raw_* are empty lists `([], [], [])`
                • master_* are search templates to lookup in `masterframe_dir`
                • sci_groups is a singleton list containing that science file
        """
        from collections import defaultdict

        def get_dict_key(sci_group):
            """Use only the values as tuple keys"""
            tuple_key = tuple(
                v
                for k, v in collapse(
                    # NameHandler.parse_params(sci_group, keys=const.SURVEY_SCIENCE_GROUP_KEYS), raise_error=True
                    NameHandler.parse_params(sci_group, keys=const.TRANSIENT_SCIENCE_GROUP_KEYS),
                    raise_error=True,
                ).items()
            )
            # return tuple_key
            return "_".join(tuple_key)

        # dict with master calib 3-tuples as keys, dict of raw bdf and sci as values
        calib_map = defaultdict(lambda: {"bias": None, "dark": None, "flat": None, "sci": []})

        for (bias, dark, flat), sci in zip(associated_calib, sci_files):
            mbias, mdark, mflat = cls(sci[0], is_pipeline=is_pipeline).preprocess.masterframe  # [0]: trust the grouping

            key = tuple((mbias, mdark, mflat))  # (tuple(bias), tuple(dark), tuple(flat))
            entry = calib_map[key]
            entry["sci"].append(sci)
            # stash the raw lists once
            if entry["bias"] is None:
                entry["bias"] = list(bias)
                entry["dark"] = list(dark)
                entry["flat"] = list(flat)

        #
        result = []

        # for _key, entry in sorted(calib_map.items(), key=lambda kv: len(kv[1]["sci"])):  # sort by number of sci groups
        # sort by # of sci frames
        for _key, entry in sorted(
            calib_map.items(), key=lambda kv: sum(len(inner) for inner in kv[1]["sci"]), reverse=True
        ):

            sci_dict = {}
            for sci_group in entry["sci"]:
                sci_group = sorted(sci_group)
                key = get_dict_key(sci_group)
                sci_dict[key] = (
                    sci_group,
                    atleast_1d(cls(sci_group, is_pipeline=is_pipeline, is_too=is_too).conjugate),
                )

            raw_bias = entry["bias"]
            raw_dark = entry["dark"]
            raw_flat = entry["flat"]
            # If too few raw calib frames, ignore them.
            if len(raw_bias) < const.NUM_MIN_CALIB:
                raw_bias = []
            if len(raw_dark) < const.NUM_MIN_CALIB:
                raw_dark = []
            if len(raw_flat) < const.NUM_MIN_CALIB:
                raw_flat = []

            sample_file = next(iter(sci_dict.values()))[0][0]
            mbias, mdark, mflat = cls(sample_file, is_pipeline=is_pipeline).preprocess.masterframe  # trust the grouping

            result.append(
                [
                    [sorted(raw_bias), sorted(raw_dark), sorted(raw_flat)],
                    [mbias, mdark, mflat],
                    sci_dict,  # a dict of tuples of lists: ([science images in this on‐date group], [processed images])
                ]
            )

        # raw calibration frames with no associated same-night science frames
        if allow_unassociated_calib and unassociated_calib and any(l for l in unassociated_calib):
            unassociated_raw_bias_groups, unassociated_raw_dark_groups, unassociated_raw_flat_groups = unassociated_calib  # fmt: skip
            for unassociated_raw_bias_group in unassociated_raw_bias_groups:
                if len(unassociated_raw_bias_group) < const.NUM_MIN_CALIB:
                    continue

                mbias = cls(unassociated_raw_bias_group, is_pipeline=is_pipeline).preprocess.masterframe
                # preprocess.mbias works too
                result.append([[sorted(unassociated_raw_bias_group), [], []], [mbias, "", ""], dict()])

            for unassociated_raw_dark_group in unassociated_raw_dark_groups:
                if len(unassociated_raw_dark_group) < const.NUM_MIN_CALIB:
                    continue

                mdark = cls(unassociated_raw_dark_group, is_pipeline=is_pipeline).preprocess.masterframe
                mbias = cls(
                    unassociated_raw_dark_group, is_pipeline=is_pipeline
                ).preprocess.mbias  # mbias needed for mdark generation

                # use pre-generated mbias saved to disk, even if raw available
                result.append([[[], sorted(unassociated_raw_dark_group), []], [mbias, mdark, ""], dict()])

            for unassociated_raw_flat_group in unassociated_raw_flat_groups:
                if len(unassociated_raw_flat_group) < const.NUM_MIN_CALIB:
                    continue

                mflat = cls(unassociated_raw_flat_group, is_pipeline=is_pipeline).preprocess.masterframe
                self = cls(unassociated_raw_flat_group, is_pipeline=is_pipeline)
                self.name.exptime = ["*"] * len(unassociated_raw_flat_group)  # * is a glob wildcard
                mdark = self.preprocess.mdark
                mbias = cls(unassociated_raw_flat_group).preprocess.mbias
                result.append([[[], [], sorted(unassociated_raw_flat_group)], [mbias, mdark, mflat], dict()])

        return result

    @classmethod
    def get_group_info(cls, raw_group):
        exptime, filter = "_", "_"
        mdark = raw_group[1][1]
        mflat = raw_group[1][2]
        if mdark:
            exptime = collapse(NameHandler(mdark).exptime)
        if mflat:
            filter = collapse(NameHandler(mflat).filter)
        return f"{filter}: {exptime}"

    @classmethod
    def resolve_weight_map_input_abspath(cls, mzdf_list: list[str]):
        """
        Input is a list of basenames of [mbias, mdark, mflat]

        Returns d_m_file, f_m_file, sig_z_file, sig_f_file
        """
        # z_m_file, d_m_file, f_m_file = (cls(s).preprocess.masterframe for s in mzdf_list)  # basename to full path
        z_m_file, d_m_file, f_m_file = cls(
            mzdf_list, is_pipeline=True
        ).preprocess._masterframe  # with vectorized PathHandler
        sig_z_file = z_m_file.replace(const.NAME_TYPE_BIAS, const.NAME_TYPE_BIAS + const.NAME_TYPE_SIGMA_SUFFIX)
        sig_f_file = f_m_file.replace(const.NAME_TYPE_FLAT, const.NAME_TYPE_FLAT + const.NAME_TYPE_SIGMA_SUFFIX)
        return d_m_file, f_m_file, sig_z_file, sig_f_file

    @staticmethod
    def master_sigma(master_file: str) -> str:
        """Sigma frame beside a master bias/dark/flat."""
        typ = NameHandler(master_file).type
        if typ.kind != const.NAME_TYPE_MASTER or typ.exposure_type not in const.CALIB_TYPES:
            raise ValueError(f"Not a master bias/dark/flat: {master_file}")
        base = os.path.basename(master_file)
        sigma = typ.exposure_type + const.NAME_TYPE_SIGMA_SUFFIX + base[len(typ.exposure_type) :]
        return os.path.join(os.path.dirname(master_file), sigma)

    @staticmethod
    def sigma_master(sigma_file: str) -> str:
        """Master bias/dark/flat beside its sigma frame."""
        typ = NameHandler(sigma_file).type
        calib = typ.exposure_type.removesuffix(const.NAME_TYPE_SIGMA_SUFFIX)
        if typ.kind != const.NAME_TYPE_MASTER or calib == typ.exposure_type or calib not in const.CALIB_TYPES:
            raise ValueError(f"Not a master bias/dark/flat sigma frame: {sigma_file}")
        base = os.path.basename(sigma_file)
        return os.path.join(os.path.dirname(sigma_file), calib + base[len(typ.exposure_type) :])

    @staticmethod
    def _stable_frame(image_type: str, unit: str | None, basename: str) -> str:
        """Stable product path under STABLE_FRAME_DIR."""
        if image_type == const.STABLE_TYPE_RTNMAP:
            return os.path.join(const.STABLE_FRAME_DIR, RTNMAP_DIRNAME, basename)
        return os.path.join(const.STABLE_FRAME_DIR, STABLE_FLAT_DIRNAME, unit, basename)

    @staticmethod
    def rtnmap(camera_serial: str | int, gain: int, n_binning: int, nightdate: str) -> str:
        """RTN map path; nightdate: first night of validity."""
        basename = NameHandler._format_masterframe(
            const.STABLE_TYPE_RTNMAP,
            None,
            None,
            add_a_day(nightdate),
            n_binning,
            gain,
            format_camera(str(camera_serial).removeprefix("C")),
        )
        return PathHandler._stable_frame(const.STABLE_TYPE_RTNMAP, None, basename)

    @staticmethod
    def stableflat(unit: str, filte: str, nightdate: str, n_binning: int, gain: int, camera_serial: str | int) -> str:
        """Stable flat path; nightdate: first night of validity."""
        basename = NameHandler._format_masterframe(
            const.STABLE_TYPE_STABLEFLAT,
            filte,
            unit,
            add_a_day(nightdate),
            n_binning,
            gain,
            format_camera(str(camera_serial).removeprefix("C")),
        )
        return PathHandler._stable_frame(const.STABLE_TYPE_STABLEFLAT, unit, basename)

    @classmethod
    def get_bpmask(cls, input: Union[str, Path, Header]) -> str | list[str]:
        from astropy.io import fits

        if isinstance(input, str | Path):
            name = NameHandler(input)
            if name.type.kind == const.NAME_TYPE_MASTER and (
                name.type.exposure_type == const.NAME_TYPE_DARK
                or name.type.exposure_type == const.NAME_TYPE_DARK + const.NAME_TYPE_SIGMA_SUFFIX
            ):
                input = cls(input).preprocess._masterframe  # ensure full path to master dark, not darksig
                return input.replace("dark", "bpmask")

            elif name.type.kind == const.NAME_TYPE_CALIBRATED:
                header = fits.getheader(input)

        elif isinstance(input, fits.Header):
            header = input

        elif isinstance(input, list):
            return collapse([cls.get_bpmask(f) for f in input])

        else:
            raise ValueError("Invalid input to find bpmask")

        calibs = [v for k, v in header.items() if "IMCMB" in k]
        mdark = NameHandler(calibs).pick_type(f"{const.NAME_TYPE_MASTER}_{const.NAME_TYPE_DARK}")
        assert isinstance(mdark, str)
        mdark = cls(mdark).preprocess._masterframe
        return mdark.replace("dark", "bpmask")


class PathPreprocess(AutoMkdirMixin, AutoCollapseMixin):
    def __init__(self, parent: PathHandler, config=None):
        self._parent = parent
        # self._single = self._parent.name._single

        # Apply config overrides if provided
        if config and hasattr(config, "path"):
            for key, val in config.preprocess.path.items():
                setattr(self, key, val)

    def __repr__(self):
        return "\n".join(f"{k}: {v}" for k, v in self.__dict__.items() if not k.startswith("_"))

    @cached_property
    def figures(self):
        return PathPreprocessFigures(self)

    @property
    def header(self):
        """Sibling ``.header`` text file(s) for each input FITS (see ``prepare_header``)."""
        return [swap_ext(f, "header") for f in self._parent._resolved_files]
        # return [swap_ext(f, "header") for f in self._parent._input_files]
        # headers: list = [swap_ext(f, "header") for f in self._parent._input_files]
        # return headers[0] if self._single else headers

    @property
    def _masterframe_dir(self):
        """returns list-wrapped masterframe_dir"""
        if isinstance(self._parent._masterframe_dir, str):
            return [self._parent._masterframe_dir] * len(self._parent.name.masterframe_basename)
        return self._parent._masterframe_dir

    @property
    def _mbias(self):
        # PathHandlerDeprecated Behavior
        # """Given mixed raw calib images, pick up only bias frames and give their
        # masterframe counterparts"""
        # result = []
        # for typ, d, s in zip(self._parent.name.type, self._masterframe_dir, self._parent.name.masterframe_basename):
        #     if typ[1] == "bias":
        #         result.append(os.path.join(d, s))
        #     elif typ[1] == "science":
        #         result.append(os.path.join(d, s[0]))
        #     else:
        #         result.append(None)

        # return result

        """Given a master frame, generates the name of mbias needed to create it"""
        return bjoin(self._parent._masterframe_dir, self._parent.name.mbias_basename)

    @property
    def mbias(self):
        return self._mbias

    @property
    def _mdark(self):
        # result = []
        # for typ, d, s in zip(
        #     self._parent.name.type, self._parent._masterframe_dir, self._parent.name.masterframe_basename
        # ):
        #     if typ[1] == "dark":
        #         result.append(os.path.join(d, s))
        #     # if typ[1] == 'dark' or typ[1] =='flat':
        #     #     pass
        #     elif typ[1] == "science":
        #         result.append(os.path.join(d, s[1]))
        #     else:
        #         result.append(None)

        # return result
        return bjoin(self._parent._masterframe_dir, self._parent.name.mdark_basename)

    @property
    def mdark(self):
        return self._mdark

    @property
    def _mflat(self):
        # result = []
        # for typ, d, s in zip(
        #     self._parent.name.type, self._parent._masterframe_dir, self._parent.name.masterframe_basename
        # ):
        #     if typ[1] == "flat":
        #         result.append(os.path.join(d, s))
        #     # if typ[1] == 'dark' or typ[1] =='flat':
        #     #     pass
        #     elif typ[1] == "science":
        #         result.append(os.path.join(d, s[2]))
        #     else:
        #         result.append(None)

        # return result
        return bjoin(self._parent._masterframe_dir, self._parent.name.mflat_basename)

    @property
    def mflat(self):
        return self._mflat

    @property
    def _masterframe(self):
        """
        This is used for grouping and lookup templates where callers need the
        target filename, but the directory should only be created at write time.
        """
        if self._parent.name._single:
            typ = self._parent.name.type
            if typ.exposure_type == const.NAME_TYPE_SCIENCE:
                return [os.path.join(self._masterframe_dir[0], s) for s in self._parent.name.masterframe_basename]
            return os.path.join(self._masterframe_dir[0], self._parent.name.masterframe_basename)

        result = []
        for typ, mfdir, basename in zip(
            self._parent.name.type, self._masterframe_dir, self._parent.name.masterframe_basename
        ):
            if typ.exposure_type == const.NAME_TYPE_SCIENCE:
                result.append([os.path.join(mfdir, s) for s in basename])
            else:
                result.append(os.path.join(mfdir, basename))
        return result

    @property
    def masterframe(self):
        """
        * This relies on const.MASTER_FRAME_DIR being set in .env

        Delegates NameHandler.masterframe_basename to make a full absolute path
        tuple(z, d, f) if science, just list[str] | str if calib
        """

        return self._masterframe

        # return bjoin(self._parent.masterframe_dir, self._parent.name.masterframe_basename)


class PathFiguresBase(AutoMkdirMixin, AutoCollapseMixin):
    def __init__(self, parent: PathPreprocess | PathAstrometry | PathPhotometry | PathImcoadd | PathImsubtract):
        self._parent = parent
        self._single = self._parent._parent.name._single

    def _regularize(self, value):
        if self._single and isinstance(value, list):
            return value[0]
        return value

    def __repr__(self):
        lines = [f"{k}: {v}" for k, v in sorted(self.__dict__.items()) if not k.startswith("_")]
        seen = {k for k in self.__dict__ if not k.startswith("_")}

        for base in type(self).__mro__:
            for name, obj in getattr(base, "__dict__", {}).items():
                if name in seen:
                    continue

                if isinstance(obj, property):
                    lines.append(f"{name}: <property>")
                    seen.add(name)
                    continue

                if obj.__class__.__name__ in ("cached_property", "CachedProperty"):
                    lines.append(f"{name}: <cached_property>")
                    seen.add(name)
                    continue

                if callable(obj) and not (name.startswith("__") and name.endswith("__")):
                    lines.append(f"{name}: <method>")
                    seen.add(name)

        return "\n".join(lines)


class PathPreprocessFigures(PathFiguresBase):

    @property
    def _figure_dir(self):
        dirs = []
        resolved_files = atleast_1d(
            getattr(self._parent._parent, "_resolved_files", None) or self._parent._parent._input_files
        )
        stored_figure_dirs = atleast_1d(getattr(self._parent._parent, "_figure_dir", []))

        for i, (resolved, typ) in enumerate(zip(resolved_files, atleast_1d(self._parent._parent.name.type))):
            if typ.kind == const.NAME_TYPE_MASTER:
                dirs.append(os.path.join(os.path.dirname(resolved), FIGURES_DIRNAME))
            else:
                dirs.append(stored_figure_dirs[i])

        return self._regularize(dirs)

    @property
    def _dir(self):
        return self._figure_dir

    @property
    def dir(self):
        return self._dir

    @property
    def _bias_hist(self):
        return self._regularize(
            bjoin(self._figure_dir, swap_ext(add_suffix(self._parent._parent.name.basename, "hist"), "jpg"))
        )

    @property
    def bias_hist(self):
        return self._bias_hist

    @property
    def _bias_image(self):
        return self._regularize(bjoin(self._figure_dir, swap_ext(self._parent._parent.name.basename, "jpg")))

    @property
    def bias_image(self):
        return self._bias_image

    @property
    def _bias_contrast(self):
        return self._regularize(
            bjoin(self._figure_dir, swap_ext(add_suffix(self._parent._parent.name.basename, "contrast"), "jpg"))
        )

    @property
    def bias_contrast(self):
        return self._bias_contrast

    @property
    def _dark_hist(self):
        return self._regularize(
            bjoin(self._figure_dir, swap_ext(add_suffix(self._parent._parent.name.basename, "hist"), "jpg"))
        )

    @property
    def dark_hist(self):
        return self._dark_hist

    @property
    def _dark_image(self):
        return self._regularize(bjoin(self._figure_dir, swap_ext(self._parent._parent.name.basename, "jpg")))

    @property
    def dark_image(self):
        return self._dark_image

    @property
    def _dark_contrast(self):
        return self._regularize(
            bjoin(self._figure_dir, swap_ext(add_suffix(self._parent._parent.name.basename, "contrast"), "jpg"))
        )

    @property
    def dark_contrast(self):
        return self._dark_contrast

    @property
    def _flat_hist(self):
        return self._regularize(
            bjoin(self._figure_dir, swap_ext(add_suffix(self._parent._parent.name.basename, "hist"), "jpg"))
        )

    @property
    def flat_hist(self):
        return self._flat_hist

    @property
    def _flat_image(self):
        return self._regularize(bjoin(self._figure_dir, swap_ext(self._parent._parent.name.basename, "jpg")))

    @property
    def flat_image(self):
        return self._flat_image

    @property
    def _bpmask_image(self):
        return self._regularize(bjoin(self._figure_dir, swap_ext(self._parent._parent.name.basename, "jpg")))

    @property
    def bpmask_image(self):
        return self._bpmask_image

    @property
    def _science_raw(self):
        return self._regularize(
            bjoin(self._figure_dir, swap_ext(add_suffix(self._parent._parent.name.basename, "raw"), "jpg"))
        )

    @property
    def science_raw(self):
        return self._science_raw

    @property
    def _science_processed(self):
        return self._regularize(bjoin(self._figure_dir, swap_ext(self._parent._parent.name.basename, "jpg")))

    @property
    def science_processed(self):
        return self._science_processed


class PathAstrometry(AutoMkdirMixin, AutoCollapseMixin):
    _mkdir_exclude = {"ref_ris_dir", "ref_custom_dir", "ref_query_dir"}

    def __init__(self, parent: PathHandler, config=None):
        self._parent = parent
        self._input_files = atleast_1d(self._parent.processed_images)

        # Default values
        self.ref_ris_dir = const.ASTRM_TILE_REF_DIR
        self.ref_custom_dir = const.ASTRM_CUSTOM_REF_DIR
        self.ref_query_dir = const.SCAMP_QUERY_DIR

        # Apply config overrides if provided
        if config and hasattr(config, "path"):
            for key, val in config.astrometry.path.items():
                setattr(self, key, val)

    def __repr__(self):
        return "\n".join(f"{k}: {v}" for k, v in self.__dict__.items() if not k.startswith("_"))

    @cached_property
    def factory(self):
        return PathAstrometryFactory(self)

    @cached_property
    def figures(self):
        return PathAstrometryFigures(self)

    @property
    def astrefcat(self) -> str:
        """Always a string path, but existence not guaranteed"""

        obj = collapse(self._parent.name.obj, raise_error=True)  # error in case of inhomogeneous objects
        # use local astrefcat if tile obs
        tile = find_ris_tile(obj)
        if tile:
            astrefcat = os.path.join(self.ref_ris_dir, f"{tile}.fits")
        else:
            nightdate = collapse(self._parent.name.nightdate, raise_error=True)
            astrefcat = os.path.join(self.ref_custom_dir, f"{obj}_{nightdate}.fits")

        return astrefcat

    # @property
    # def solvefield_outputs(self):
    #     exts = ["solved", "axy", "corr", "match", "rdls", "wcs"]  # -indx.xyls?
    #     return tuple([swap_ext(image, ext) for ext in exts] for image in self.input_files)


class PathAstrometryFactory(AutoMkdirMixin, AutoCollapseMixin):
    def __init__(self, parent: PathAstrometry):
        self._parent = parent

    @property
    def dir(self) -> str:
        return os.path.join(self._parent._parent.factory_dir, ASTRM_DIRNAME)

    @cached_property
    def soft_link(self) -> str | List[str]:
        return [os.path.join(self.dir, os.path.basename(s)) for s in atleast_1d(self._parent._input_files)]

    @property
    def catalog(self) -> str | List[str]:
        return [add_suffix(inim, "cat") for inim in atleast_1d(self.soft_link)]

    @property
    def solvefield_image(self) -> str | List[str]:
        return add_suffix(self.soft_link, "solved")

    @property
    def solved_head(self) -> str | List[str]:
        return swap_ext(self.catalog, "head")

    @property
    def matched_catalog(self) -> str | List[str]:
        return add_suffix(self.catalog, "matched")

    @property
    def scamp_input_manifest(self) -> str:
        return os.path.join(self.dir, "scamp_input.cat")

    @staticmethod
    def astref_tmpfs_dir() -> str | None:
        """per-process tmpfs dir; None if unusable"""
        try:
            os.makedirs(const.ASTREF_TMPFS_DIR, exist_ok=True)
        except OSError:
            return None
        if os.path.isdir(const.ASTREF_TMPFS_DIR) and os.access(const.ASTREF_TMPFS_DIR, os.W_OK):
            return os.path.join(const.ASTREF_TMPFS_DIR, str(os.getpid()))
        return None

    @property
    def epoch_astrefcat(self) -> str | List[str]:
        tmpfs_dir = self.astref_tmpfs_dir()
        if tmpfs_dir is None:
            return add_suffix(self.catalog, "astref")
        stems = [os.path.splitext(os.path.basename(s))[0] for s in atleast_1d(self._parent._input_files)]
        return [os.path.join(tmpfs_dir, f"{stem}_astref.fits") for stem in stems]

    @property
    def joint_epoch_astrefcat(self) -> str:
        tmpfs_dir = self.astref_tmpfs_dir()
        return os.path.join(tmpfs_dir or self.dir, "joint_astref.fits")

    def evaluation_cards(self, suffix: str = "wcs") -> str | List[str]:
        return swap_ext(add_suffix(self.catalog, f"{suffix}_eval_cards"), "txt")


class PathAstrometryFigures(PathFiguresBase):
    @property
    def _dir(self) -> str:
        return self._regularize(bjoin(self._parent._parent._figure_dir, ASTRM_DIRNAME))

    @property
    def dir(self) -> str:
        return self._dir

    def _evaluation_plot(self, suffix: str = "wcs") -> str | List[str]:
        basenames = [os.path.basename(path) for path in atleast_1d(self._parent._parent._input_files)]
        return self._regularize(bjoin(self._dir, swap_ext(add_suffix(basenames, suffix), "jpg")))

    def evaluation_plot(self, suffix: str = "wcs") -> str | List[str]:
        self.dir  # mkdir
        return self._evaluation_plot(suffix)


class PathPhotometry(AutoMkdirMixin, AutoCollapseMixin):
    _mkdir_exclude = {"ref_ris_dir", "ref_gaia_dir"}

    def __init__(self, parent: PathHandler, config=None):
        self._parent = parent

        self.ref_ris_dir = const.PHOT_REF_DIR
        self.ref_gaia_dir = const.GAIA_REF_DIR

        # Apply config overrides if provided
        if config and hasattr(config, "path"):
            for key, val in config.photometry.path.items():
                setattr(self, key, val)

    def __repr__(self):
        return "\n".join(f"{k}: {v}" for k, v in self.__dict__.items() if not k.startswith("_"))

    def get_ref_cat(self, obj: str, ref_cat_type: str = "GaiaXP"):

        if ref_cat_type == "GaiaXP_cor":
            ref_cat = os.path.join(self.ref_ris_dir, f"cor_gaiaxp_dr3_synphot_{obj}.csv")
        elif ref_cat_type == "GaiaXP":
            ref_cat = os.path.join(self.ref_ris_dir, f"gaiaxp_dr3_synphot_{obj}.csv")
        else:
            raise ValueError(f"Invalid reference catalog type: {ref_cat_type}. It should be 'GaiaXP' or 'GaiaXP_cor'")

        return ref_cat

    @property
    def tmp_dir(self):
        # # factory_dir is cwd/difference/tmp for non-pipeline, not cwd/tmp
        # # add hoc for diffim inputs to share the same tmp as the other processes
        return os.path.join(self._parent.factory_dir, PHOTOMETRY_DIRNAME)

    @cached_property
    def figures(self):
        return PathPhotometryFigures(self)

    @property
    def prep_catalog(self):
        input = self._parent.name.basename
        return bjoin(self.tmp_dir, add_suffix(add_suffix(input, "prep"), "cat"))

    @property
    def main_catalog(self):
        """intermediate sextractor output"""
        input = self._parent.name.basename
        return bjoin(self.tmp_dir, swap_ext(input, "cat"))

    @property
    def final_catalog(self):
        """final pipeline output catalog"""
        input = self._parent._input_files
        return add_suffix(input, "cat")

    # def __getattr__(self, name):
    #     # run file-dependent path definitions once?
    #     pass


class PathImcoadd(AutoMkdirMixin, AutoCollapseMixin):
    def __init__(self, parent: PathHandler, config=None):
        self._parent = parent

        # Apply config overrides if provided
        if config and hasattr(config, "path"):
            for key, val in config.imcoadd.path.items():
                setattr(self, key, val)

    def __repr__(self):
        return "\n".join(f"{k}: {v}" for k, v in self.__dict__.items() if not k.startswith("_"))

    @property
    def tmp_dir(self):
        return os.path.join(self._parent.factory_dir, IMCOADD_TMP_DIRNAME)

    @property
    def figure_dir(self):
        return os.path.join(self._parent.figure_dir, IMCOADD_TMP_DIRNAME)

    @property
    def coadd_image_basename(self):
        # names = NameHandler(self._parent._input_files)
        names = self._parent.name
        _ = collapse(names.type, raise_error=True)  # ensure input images are coherent
        total_exptime = np.sum(names.exptime)
        exptime_str = format_exptime(total_exptime, type="coadd")
        # use the datetime of the last image
        unit = collapse(names.unit, force=True)
        datetime = mean_datetime(x) if isinstance(x := names.datetime, list) else x
        fname = f"{names.obj_collapse}_{names.filter_collapse}_{unit}_{datetime}_{exptime_str}_coadd.fits"
        suffix = self._config_suffix
        return add_suffix(fname, suffix) if suffix else fname

    @property
    def _config_suffix(self) -> str:
        """Whatever distinguishes this config's stem from its default stem.

        Taken from the config name rather than kept as a config key, so a reloaded config
        still produces the same coadd name; the stem is the differentiator everywhere else.
        """
        yml = collapse(self._parent.sciproc_output_yml, force=True)
        stem = os.path.splitext(os.path.basename(str(yml)))[0]
        prefix = f"{self._parent.name.obj_collapse}_{self._parent.name.filter_collapse}"
        if not self._parent.settings.is_multi_epoch:
            nightdate = collapse(atleast_1d(self._parent.name.nightdate), raise_error=True)
            prefix = f"{prefix}_{nightdate}"
        prefix = f"{prefix}_"
        suffix = stem[len(prefix) :] if stem.startswith(prefix) else ""
        if suffix.startswith("ToO_"):
            return ""
        return suffix.split("_ToO_", 1)[0]

    @property
    def coadd_image(self):
        # cross-filter: the white product is named from the config stem, not from the inputs
        if self._parent.settings.config_type == const.CONFIG_TYPE_CROSSFILTER:
            return self._parent.crossfilter.white_image
        # multi-epoch: global coadd dir; single-epoch: daily dir (working_dir/cwd fallback when not pipeline)
        if self._parent.settings.is_multi_epoch:
            return bjoin(self._parent.coadd_dir, self.coadd_image_basename)
        return os.path.join(self._parent.daily_coadd_dir, self.coadd_image_basename)

    @property
    def coadd_weight_image(self):
        return PathHandler.weight_map(self.coadd_image)

    @cached_property
    def factory(self):
        return PathImcoaddFactory(self)


class PathCrossFilter(AutoMkdirMixin, AutoCollapseMixin):
    def __init__(self, parent: PathHandler):
        self._parent = parent

    @property
    def config_stem(self) -> str:
        if self._parent.settings.config_file is not None:
            return os.path.splitext(os.path.basename(str(self._parent.settings.config_file)))[0]
        obj = collapse(atleast_1d(self._parent.name.obj), raise_error=True)
        stem = f"{obj}_{const.WHITE_FILTER}"
        if not self._parent.settings.is_multi_epoch:
            nightdate = collapse(atleast_1d(self._parent.name.nightdate), raise_error=True)
            if not nightdate:
                raise ValueError(f"Daily cross-filter stem for {obj} requires a nightdate")
            stem = f"{stem}_{nightdate}"
        suffix = str(self._parent.settings.config_suffix or "").strip("_")
        if suffix:
            if not suffix.replace("-", "").replace("_", "").isalnum():
                raise ValueError(f"Invalid cross-filter config suffix: {suffix!r}")
            stem = f"{stem}_{suffix}"
        return stem

    @property
    def output_dir(self) -> str:
        if self._parent.settings.config_file is not None:
            return os.path.dirname(str(self._parent.settings.config_file))

        obj = collapse(atleast_1d(self._parent.name.obj), raise_error=True)
        if self._parent.settings.is_pipeline:
            # working_dir never reroutes pipeline products (same rule as sciproc paths)
            if self._parent.settings.is_multi_epoch:
                common_parent = os.path.commonpath([os.path.dirname(path) for path in self._parent._input_files])
                return os.path.join(common_parent, const.WHITE_FILTER)
            processed_root = collapse(self._parent._output_parent_dir, raise_error=True)
            nightdate = collapse(atleast_1d(self._parent.name.nightdate), raise_error=True)
            return os.path.join(processed_root, nightdate, obj, const.WHITE_FILTER)

        anchor = str(Path(self._parent.settings.working_dir or os.getcwd()).absolute())
        return os.path.join(anchor, const.WHITE_FILTER)

    @property
    def factory_dir(self) -> str:
        obj = collapse(atleast_1d(self._parent.name.obj), raise_error=True)
        if self._parent.settings.is_pipeline:
            if self._parent.settings.is_multi_epoch:
                root = self._parent.settings.factory_scratch or const.FACTORY_DIR
                base = os.path.join(root, MULTI_EPOCH_DIRNAME, obj, const.WHITE_FILTER)
            else:
                root = collapse(self._parent._factory_parent_dir, raise_error=True)
                nightdate = collapse(atleast_1d(self._parent.name.nightdate), raise_error=True)
                base = os.path.join(root, nightdate, obj, const.WHITE_FILTER)
        else:
            base = os.path.join(self.output_dir, TMP_DIRNAME)
        return os.path.join(base, self.config_stem)

    @property
    def output_yml(self) -> str:
        if self._parent.settings.config_file is not None:
            return str(self._parent.settings.config_file)
        return os.path.join(self.output_dir, f"{self.config_stem}.yml")

    @property
    def output_log(self) -> str:
        return swap_ext(self.output_yml, "log")

    @property
    def coadd_dir(self) -> str:
        # mirrors the per-filter layout: daily <filter>/coadd/, multi-epoch flat
        if self._parent.settings.is_multi_epoch:
            return self.output_dir
        return os.path.join(self.output_dir, DAILY_COADD_DIRNAME)

    @property
    def white_image(self) -> str:
        return os.path.join(self.coadd_dir, f"{self.config_stem}_coadd.fits")

    @property
    def source_catalog(self) -> str:
        return add_suffix(self.white_image, "cat")


class PathPhot7DS(AutoMkdirMixin, AutoCollapseMixin):
    """phot7ds output paths; every sibling derives from the catalog stem, matching phot7ds itself."""

    _mkdir_exclude = {"stem"}

    def __init__(self, parent: PathHandler):
        self._parent = parent

    @property
    def output_dir(self) -> str:
        return os.path.join(self._parent.crossfilter.output_dir, "phot7ds")

    @property
    def stem(self) -> str:
        obj = collapse(atleast_1d(self._parent.name.obj), raise_error=True)
        suffix = str(self._parent.settings.config_suffix or "").strip("_")
        return f"{obj}_7DS_phot" + (f"_{suffix}" if suffix else "")

    @property
    def catalog(self) -> str:
        return os.path.join(self.output_dir, f"{self.stem}.fits")

    @property
    def raw_catalog(self) -> str:
        return os.path.join(self.output_dir, f"{self.stem}_raw.fits")

    @property
    def mask(self) -> str:
        return os.path.join(self.output_dir, f"{self.stem}_mask.fits")

    @property
    def manifest(self) -> str:
        return os.path.join(self.output_dir, f"{self.stem}_manifest.json")

    @property
    def log(self) -> str:
        return os.path.join(self.output_dir, f"{self.stem}.log")

    @property
    def sepp_script(self) -> str:
        return os.path.join(self.output_dir, f"{self.stem}_sepp.py")


class PathImcoaddFactory(AutoMkdirMixin, AutoCollapseMixin):
    """Intermediate/output product paths for the ImCoadd stages.

    Keyed on the parent PathHandler's input images. The legacy routine chains
    the stage suffixes (bkgsub -> interp -> conv), so each product is a pure
    function of the original basenames. SWarp-resampled products are named by
    SWarp after whatever images it receives at runtime, so they are exposed as
    small methods taking that input list rather than as properties.
    """

    def __init__(self, parent: PathImcoadd):
        self._parent = parent
        self._input_files = atleast_1d(self._parent._parent._input_files)

    def __repr__(self):
        return "\n".join(f"{k}: {v}" for k, v in self.__dict__.items() if not k.startswith("_"))

    @property
    def _basenames(self) -> List[str]:
        return [os.path.basename(f) for f in self._input_files]

    @property
    def _config_yml(self) -> str:
        parent = self._parent._parent
        return (
            parent.crossfilter.output_yml
            if parent.settings.config_type == const.CONFIG_TYPE_CROSSFILTER
            else parent.sciproc_output_yml
        )

    @property
    def _config_stem(self) -> str:
        yml = collapse(self._config_yml, force=True)
        return os.path.splitext(os.path.basename(str(yml)))[0]

    @property
    def _config_scope(self) -> str:
        """Sub-path isolating stages whose output depends on imcoadd options.

        Many coadd configs share one ``{obj}/{filter}`` factory dir and their intermediates
        carry identical names, so every stage is scoped rather than a hand-picked subset:
        which stages an option affects is not a fact this module can keep in sync as
        options are added, and getting it wrong reuses another config's products silently.
        Canonical single-epoch runs already have a per-nightdate factory dir.
        """
        parent = self._parent._parent
        if parent.settings.is_multi_epoch:
            return self._config_stem
        if parent.settings.config_type == const.CONFIG_TYPE_CROSSFILTER:
            return ""
        obj = collapse(atleast_1d(parent.name.obj), raise_error=True)
        filte = collapse(atleast_1d(parent.name.filter), raise_error=True)
        nightdate = collapse(atleast_1d(parent.name.nightdate), raise_error=True)
        return "" if self._config_stem == f"{obj}_{filte}_{nightdate}" else self._config_stem

    # ---- stage directories (under imcoadd tmp_dir, scoped per config) ----
    @property
    def source_mask_dir(self) -> str:
        return os.path.join(self._parent.tmp_dir, self._config_scope, "srcmask")

    @property
    def source_mask_dump_dir(self) -> str:
        yml = collapse(self._config_yml, force=True)
        return os.path.join(os.path.dirname(str(yml)), "source_masks", self._config_stem)

    @property
    def manifest_file(self) -> str:
        """Stat-validated option cache for this scope's intermediates (see ImCoadd._manifest_*)."""
        return os.path.join(self._parent.tmp_dir, self._config_scope, "manifest.json")

    @property
    def interp_dir(self) -> str:
        return os.path.join(self._parent.tmp_dir, self._config_scope, "interp")

    @property
    def weight_dir(self) -> str:
        return os.path.join(self._parent.tmp_dir, self._config_scope, "weight")

    @property
    def bkgsub_dir(self) -> str:
        return os.path.join(self._parent.tmp_dir, self._config_scope, "bkgsub")

    @property
    def mask_dir(self) -> str:
        return os.path.join(self._parent.tmp_dir, self._config_scope, "mask")

    @property
    def conv_dir(self) -> str:
        return os.path.join(self._parent.tmp_dir, self._config_scope, "conv")

    # ---- joint WCS (SCAMP over every input's catalog; one .head per single, read by SWarp) ----
    @property
    def joint_wcs_dir(self) -> str:
        return os.path.join(self._parent.tmp_dir, self._config_scope, "joint_wcs")

    @property
    def joint_wcs_manifest(self) -> str:
        return os.path.join(self.joint_wcs_dir, "scamp_input.cat")

    @property
    def joint_wcs_heads(self) -> List[str]:
        return [os.path.join(self.joint_wcs_dir, swap_ext(b, "head")) for b in self._basenames]

    @property
    def joint_wcs_eval_cards(self) -> List[str]:
        return [
            os.path.join(self.joint_wcs_dir, swap_ext(add_suffix(b, "joint_wcs_eval_cards"), "txt"))
            for b in self._basenames
        ]

    @property
    def joint_wcs_matched(self) -> List[str]:
        return [os.path.join(self.joint_wcs_dir, add_suffix(b, "joint_wcs_matched")) for b in self._basenames]

    # ---- stage products, named after what that stage actually consumed ----
    def stage_images(self, stage_inputs, suffix: str, subdir: str) -> List[str]:
        """``<subdir>/<basename of each input>_<suffix>.fits``.

        Deriving the name from the stage's own runtime input, rather than from the
        original config input plus a fixed suffix chain, is what lets two routines run
        the same stages in different orders without colliding: the filename records what
        was done in the order it was done. Suffixes in use: ``bkgsub``, ``bkg``,
        ``bkgrms``, ``fovmask``, ``srcmask``, ``interp``, ``weight``.
        """
        return [os.path.join(subdir, add_suffix(os.path.basename(f), suffix)) for f in atleast_1d(stage_inputs)]

    # ---- coadd output companions (single coadd) ----
    @property
    def coadd_weight_image(self) -> str:
        return self._parent.coadd_weight_image

    @property
    def coadd_footprint_image(self) -> str:
        """How many frames contributed to each output pixel. Not a mask: whether
        bad-pixel-touched samples are excluded from the count is
        `imcoadd.badpix_reprojection_policy`'s decision."""
        return PathHandler.footprint(self._parent.coadd_image)

    @property
    def coadd_mask_image(self) -> str:
        return PathHandler.mask(self._parent.coadd_image)

    @property
    def coadd_counts_image(self) -> str:
        """Canonical coverage/provenance product: integer count planes, one per rejection reason."""
        return PathHandler.counts(self._parent.coadd_image)

    @property
    def coadd_psfmodel_image(self) -> str:
        """Proper-coadd PSF stamp: a persistent product beside the coadd, not an auxiliary plane."""
        return PathHandler.psfmodel(self._parent.coadd_image)

    # ---- check plots (JPEG) ----
    @property
    def _figure_dir(self) -> str:
        return collapse(self._parent._parent._figure_dir, force=True)

    @property
    def figure_dir(self) -> str:
        """The coadd's own figure sits here, beside the counts check plot it is blinked against."""
        return self._figure_dir

    @property
    def _check_plot_dir(self) -> str:
        scope = self._config_scope
        return (
            os.path.join(self._figure_dir, IMCOADD_DIRNAME, scope)
            if scope
            else os.path.join(self._figure_dir, IMCOADD_DIRNAME)
        )

    @property
    def check_plot_dir(self) -> str:
        """Per-frame check plots, flat under figures/imcoadd unless a config_suffix scopes the run."""
        return self._check_plot_dir

    @property
    def coadd_counts_figure(self) -> str:
        return os.path.join(self.figure_dir, swap_ext(os.path.basename(self.coadd_counts_image), "jpg"))

    def source_mask_figures(self, stage_inputs) -> List[str]:
        """One background-mask check plot per frame."""
        return self._check_plots(stage_inputs, "srcmask")

    def background_figures(self, stage_inputs) -> List[str]:
        """One mesh-background check plot per frame."""
        return self._check_plots(stage_inputs, "bkg")

    def _check_plots(self, stage_inputs, suffix: str) -> List[str]:
        return [
            os.path.join(self._check_plot_dir, swap_ext(add_suffix(os.path.basename(f), suffix), "jpg"))
            for f in atleast_1d(stage_inputs)
        ]

    # ---- inverted bpmask staged in tmp_dir for the bpm SWarp pass ----
    def bpmask_inverted(self, bpmask_file) -> str:
        return os.path.join(self._parent.tmp_dir, os.path.basename(bpmask_file))

    # ---- SWarp resampled products (named by SWarp from its runtime inputs) ----
    def swarp_resample_dir(self, pass_type: str = "") -> str:
        return os.path.join(self._parent.tmp_dir, self._config_scope, pass_type, "resamp")

    def resampled_images(self, swarp_inputs, pass_type: str = "") -> List[str]:
        rdir = self.swarp_resample_dir(pass_type)
        return [os.path.join(rdir, add_suffix(os.path.basename(f), "resamp")) for f in atleast_1d(swarp_inputs)]

    def resampled_weight_images(self, resampled_images, pass_type: str = "wht") -> List[str]:
        rdir = self.swarp_resample_dir(pass_type)
        return [os.path.join(rdir, swap_ext(os.path.basename(f), "weight.fits")) for f in atleast_1d(resampled_images)]


class PathImsubtract(AutoMkdirMixin, AutoCollapseMixin):
    _mkdir_exclude = {"ref_image_dir"}

    def __init__(self, parent: PathHandler, config=None):
        self._parent = parent

        self.ref_image_dir = const.REF_IMAGE_DIR
        # # input is output_dir/difference/*.fits
        # self._diff_input = os.path.dirname(self._parent.output_dir) == "difference"

        # Apply config overrides if provided
        if config and hasattr(config, "path"):
            for key, val in config.imsubtract.path.items():
                setattr(self, key, val)

    def __repr__(self):
        return "\n".join(f"{k}: {v}" for k, v in self.__dict__.items() if not k.startswith("_"))

    @property
    def tmp_dir(self):
        return os.path.join(self._parent.factory_dir, IMSUBTRACT_TMP_DIRNAME)

    @property
    def figure_dir(self):
        return os.path.join(self._parent.figure_dir, IMSUBTRACT_TMP_DIRNAME)

    @property
    def diffim(self):
        # return bjoin(self._parent.output_dir, "difference", add_suffix(self._parent._input_files, "diff"))
        processed = atleast_1d(self._parent.processed_images)
        input = [os.path.basename(p) for p in processed]
        return bjoin(self._parent.output_dir, DIFFIM_DIRNAME, add_suffix(input, "diff"))


class PathPhotometryFigures(PathFiguresBase):
    @property
    def _basenames(self) -> List[str]:
        return [os.path.basename(p) for p in atleast_1d(self._parent._parent._input_files)]

    @property
    def _dir(self) -> str:
        return self._regularize(bjoin(self._parent._parent._figure_dir, PHOTOMETRY_DIRNAME))

    @property
    def dir(self) -> str:
        return self._dir

    @property
    def _filter_check(self) -> str | List[str]:
        return self._regularize(bjoin(self._dir, swap_ext(add_suffix(self._basenames, "filtercheck"), "jpg")))

    @property
    def filter_check(self) -> str | List[str]:
        return self._filter_check

    def _zp(self, mag_key: str, filt: str | None = None) -> str | List[str]:
        suffix = mag_key if filt is None else f"{mag_key}_{filt}"
        return self._regularize(bjoin(self._dir, swap_ext(add_suffix(self._basenames, suffix), "jpg")))

    def zp(self, mag_key: str, filt: str | None = None) -> str | List[str]:
        self.dir  # mkdir
        return self._zp(mag_key, filt)
