from __future__ import annotations
import os
import getpass
from typing import Any, List, Dict, Tuple, Optional, Union, Literal
import datetime
import numpy as np
import psycopg
import itertools
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields

# astropy
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.table import Table, hstack, MaskedColumn
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.stats import sigma_clip

from ..services.logger import Logger
from ..services.memory import MemoryMonitor
from ..services.queue import QueueManager
from ..services.database.base import DatabaseError
from ..services.database.handler import DatabaseHandler, database_failure
from ..services.database.image_qa import ImageQATable
from ..services.checker import Checker, qa_criterion, stage_order

from ..config.utils import get_key
from ..utils import time_diff_in_seconds, force_symlink, collapse
from ..config import SciProcConfiguration
from ..config.base import ConfigNode
from .. import external
from ..const import (
    PIXSCALE,
    ALL_FILTERS,
    CLEAR_FILTER,
    SECOND_FILTERS,
    TRUST_ACTIVE_FILTERS_NIGHTDATE,
    SECOND_FILTER_ADDITION_NIGHTDATE,
    NAME_TYPE_RAW,
    NAME_TYPE_FLAT,
    NAME_TYPE_SCIENCE,
    ENSURE_DB,
    FRAME_THREAD_THRESHOLD,
    FRAME_THREADS,
)
from ..const.crossfilter import WHITE_PHOTOMETRY_SPEC
from .const import (
    BACKPHOT_ANNULUS,
    BACKPHOT_PIPEMESH,
    BACKPHOT_UNCORR,
    ESTIMATOR_MAX_R,
    ESTIMATOR_MIN_BOXES,
    HOTPANTS_NRX,
    HOTPANTS_NRY,
    LOCAL_SKY_SEX_VARS,
    MATCH_RADIUS,
    MESH_SKY_SEX_VARS,
    PHOTFRACTION,
    QUERY_RADIUS,
    REF_MAG_LOWER,
    REF_MAG_UPPER,
    REFCATNAME,
)
from ..const.sciproc import (
    COADD_PHOTOMETRY_SPEC,
    DIFFERENCE_PHOTOMETRY_SPEC,
    ProcessSpec,
    REJECTION_PROCESS_HEADER_KEY,
    SCIPROCESS_REGISTRY,
    SINGLE_PHOTOMETRY_SPEC,
)
from ..services.setup import BaseSetup
from ..services.version_check import RuntimeVersionMixin
from ..tools.table import match_two_catalogs, build_condition_mask
from ..path.path import PathHandler
from ..io.cfitsldac import write_ldac
from ..utils.header import get_header_key, remove_padded_header_key, update_padded_header_smart
from ..services.inspection import INSPCOMM_KEY, machine_reject
from ..utils.tile import is_ris_tile
from ..errors import (
    # process errors
    SinglePhotometryError,
    CoaddPhotometryError,
    DifferencePhotometryError,
    SystemError,
    PathHandlerError,
    # kind errors
    NotEnoughSourcesError,
    NoReferenceSourceError,
    FilterCheckError,
    FilterInventoryError,
    SkyCovarianceNotMeasuredError,
    InferredFilterMismatchError,
    FilterMismatchError,
    ConnectionError,
    PreviousStageError,
    PrerequisiteNotMetError,
    UnknownError,
)

from . import utils as phot_utils
from . import local_sky
from .plotting import plot_zp, plot_filter_check

MIN_STDNUMB = qa_criterion("STDNUMB")["value"]  # science.json's `gte` floor: fewer ZP stars make EZP_AUTO meaningless


class Photometry(BaseSetup, DatabaseHandler, Checker, RuntimeVersionMixin):
    """
    A wrapper class of PhotometrySingle.
    Dispatches to PhotometrySingle based on the photometry_mode:
        - single_photometry
        - coadd_photometry
        - difference_photometry
    """

    _process_registry = SCIPROCESS_REGISTRY
    _process_errors = {
        SINGLE_PHOTOMETRY_SPEC: SinglePhotometryError,
        COADD_PHOTOMETRY_SPEC: CoaddPhotometryError,
        DIFFERENCE_PHOTOMETRY_SPEC: DifferencePhotometryError,
    }

    def __init__(
        self,
        config: Any = None,
        logger: Any = None,
        queue: Union[bool, QueueManager] = False,
        images: Optional[List[str]] = None,
        photometry_mode: str = None,
        ref_cat_type: Optional[str] = None,
    ) -> None:
        """
        Initialize the Photometry class.

        Photometry will know its mode based on self.config.flag., but it is
        safer to explicitly set the mode when re-running scidata reduction,
        where the flags can be out of sync.
        """
        super().__init__(config, logger, queue)

        if photometry_mode is not None:
            self._process_spec = self._process_registry.get(photometry_mode)
        elif not self.config_node.flag.single_photometry and not get_key(
            self.config_node.settings, "is_multi_epoch", False
        ):
            # a multi-epoch config's chain starts at coadd: its singles were photometered under their nightly configs
            self._process_spec = SINGLE_PHOTOMETRY_SPEC
        elif not self.config_node.flag.coadd_photometry:
            self._process_spec = COADD_PHOTOMETRY_SPEC
        elif not self.config_node.flag.difference_photometry:
            self._process_spec = DIFFERENCE_PHOTOMETRY_SPEC
        else:
            self.logger.debug(f"photometry mode undefined: {photometry_mode}")
            raise self.logger.process_error.exception(ValueError)(
                "Unexpected photometry mode: check if flags are sequentially turned on for single_photometry, combined_photometry, and difference_photometry"
            )

        self._photometry_mode = self._process_spec.photometry_mode
        self._process_error = self._process_errors[self._process_spec]
        phot_conf = getattr(self.config_node, self._process_spec.config_section)
        self.ref_cat_type = ref_cat_type or REFCATNAME

        if self._process_spec is SINGLE_PHOTOMETRY_SPEC:
            self.logger.process_error = self._process_error
            self.input_images = images or self.config_node.input.calibrated_images
            self.logger.debug("Running single photometry")
        else:
            self.logger.process_error = self._process_error
            input_key = self._process_spec.input_key
            if input_key is None:
                raise ValueError(f"No input key registered for {self._process_spec.name}")
            phot_conf.input_images = images or [x] if (x := get_key(self.config_node.input, input_key)) else None
            self.input_images = phot_conf.input_images
            self.logger.debug(f"Running {self._photometry_mode}")

        self.logger.info(f"Photometry mode: {self._photometry_mode}")

        self.qa_ids = []
        DatabaseHandler.__init__(
            self, use_database=self.config_node.settings.is_pipeline, is_too=self.config_node.settings.is_too
        )

        if self.is_connected:
            self.process_status_id = self.create_process_data(self.config_node)
            self.reset_exceptions(self._process_spec.name)

            if self.process_status_id is not None:
                from ..services.database.handler import ExceptionHandler

                self.logger.database = ExceptionHandler(self.process_status_id)

            if self.too_id is not None:
                self.logger.debug(f"Initialized DatabaseHandler for ToO data management, ToO ID: {self.too_id}")
            else:
                self.logger.debug(
                    f"Initialized DatabaseHandler for pipeline and QA data management, Pipeline ID: {self.process_status_id}"
                )
            self.update_progress(
                self._process_registry.configured_progress(self._process_spec),
                f"{self._photometry_mode}-configured",
            )

    def _collect_qa_ids(self) -> None:
        # Align with astrometry: image_qa rows are created there; photometry must refresh them from the FITS
        # header after SEEING / photometry keywords are written. Without these IDs, run() never calls update_data.
        # Collected after the sanity filter, so the ids stay aligned with self.input_images.
        self.qa_ids = []
        if self.process_status_id is not None and self.image_qa is not None and self.input_images:
            for image in self.input_images:
                image_name = os.path.basename(image).replace(".fits", "")
                qa_id = self.image_qa.read_data_by_params(image_name=image_name)  # the owner may be a preprocess config
                self.qa_ids.append(qa_id)

    @classmethod
    def from_list(cls, images: List[str], working_dir=None) -> Optional["Photometry"]:
        """
        Create Photometry instance from a list of image paths.

        Args:
            images: List of paths to image files

        Returns:
            Photometry instance
        """
        for image in images:
            if not os.path.exists(image):
                raise FileNotFoundError(f"File does not exist: {image}")

        config = SciProcConfiguration.user_config(input_images=images, working_dir=working_dir, logger=True)
        return cls(config=config)

    @property
    def sequential_task(self):
        """[(number, name, use_gpu), ...]"""
        return [(1, "run", False)]

    def run(self, overwrite=False) -> None:
        """
        Run photometry on all configured images.

        Processes images either sequentially or in parallel depending on queue configuration.
        Updates configuration flags and performs memory cleanup after completion.

        Overwrite does nothing for now. Overwrite all by default
        """
        overwrite = self.resolve_overwrite(overwrite)
        st = time.time()
        self.logger.info(f"Start 'Photometry'")

        if self._process_spec is SINGLE_PHOTOMETRY_SPEC:
            # the filter needs the resolved overwrite, and redefines self.path and self.input_images
            self.apply_sanity_filter_and_report(
                current_process=self._process_spec,
                overwrite=overwrite,
            )
            getattr(self.config_node, self._process_spec.config_section).input_images = self.input_images
        self._collect_qa_ids()

        if not self.input_images:  # exception for when input.difference_image is not set.
            self.logger.debug(f"input_images: {self.input_images}")
            if self._process_spec is DIFFERENCE_PHOTOMETRY_SPEC:
                self.logger.info(f"No input images found. Skipping {self._photometry_mode}.")

                self.update_progress(
                    self._process_registry.completed_progress(self._process_spec),
                    f"{self._photometry_mode}-completed",
                )
                if self.is_too and self.too_id is not None:
                    interim_notice = self.too_db.read_data_by_id(self.too_id).get("interim_notice")

                    if interim_notice == 0:
                        self.too_db.send_interim_notice_email(
                            self.too_id, dtype="coadd", finished_filter=self.image_info.filter
                        )

                    self.too_db.mark_completed(self.too_id)
                return
            else:
                self.logger.error(
                    f"No input images found in {self._photometry_mode}.",
                    self._process_error.EmptyInputAfterSanityRejection,
                )
                raise self._process_error.EmptyInputAfterSanityRejectionError(
                    f"No input images found in {self._photometry_mode}."
                )
        if self._process_spec in (COADD_PHOTOMETRY_SPEC, WHITE_PHOTOMETRY_SPEC):
            phot_conf = getattr(self.config_node, self._process_spec.config_section)
            mesh_sky = (
                self._process_spec is COADD_PHOTOMETRY_SPEC
                and not phot_utils.local_backphoto(phot_conf)
                and all(phot_utils.mean_sky_subtracted(fits.getheader(image)) for image in self.input_images)
            )
            phot_conf.sex_vars = {
                **(getattr(phot_conf, "sex_vars", None) or {}),
                **(MESH_SKY_SEX_VARS if mesh_sky else LOCAL_SKY_SEX_VARS),
            }
        try:
            if self.queue:
                self._run_parallel(overwrite=overwrite)
            elif len(self.input_images) > FRAME_THREAD_THRESHOLD:
                self._run_threaded(overwrite=overwrite)
            else:
                self._run_sequential(overwrite=overwrite)

            if self.is_connected and self.image_qa is not None:
                for image, qa_id in zip(self.input_images, self.qa_ids):
                    if qa_id is None:
                        self.logger.warning(
                            f"No image_qa row for {os.path.basename(image)}; header changes were not mirrored"
                        )
                        continue
                    qa_data = ImageQATable.from_file(image)
                    self.image_qa.update_data(qa_id, **qa_data.to_dict())

            self.update_progress(
                self._process_registry.completed_progress(self._process_spec),
                f"{self._photometry_mode}-completed",
            )

            if self.is_too and self.too_id is not None and self._process_spec is DIFFERENCE_PHOTOMETRY_SPEC:
                interim_notice = self.too_db.read_data_by_id(self.too_id).get("interim_notice")

                if interim_notice == 0:
                    self.too_db.send_interim_notice_email(
                        self.too_id, dtype="difference", finished_filter=self.image_info.filter
                    )

                self.too_db.mark_completed(self.too_id)

            setattr(self.config_node.flag, self._process_spec.name, True)
            self.record_runtime_version()

            self.logger.info(f"'Photometry' is Completed in {time_diff_in_seconds(st)} seconds")
            self.logger.debug(MemoryMonitor.log_memory_usage)
        except Exception as e:
            self.logger.error(f"Photometry failed: {str(e)}", e, exc_info=True)
            raise

    def _run_parallel(self, overwrite=True) -> None:
        """Process images in parallel using queue system."""
        task_ids = []
        for i, image in enumerate(self.input_images):
            process_name = f"{self.config_node.name} - single photometry - {i+1} of {len(self.input_images)}"
            single_config = self.config_node.extract_single_image_config(i)
            diff_phot = self._process_spec is DIFFERENCE_PHOTOMETRY_SPEC

            phot_single = PhotometrySingle(
                single_config,
                logger=self.logger,
                ref_cat_type=self.ref_cat_type,
                reset_count=i == 0,
                total_image=len(self.input_images),
                difference_photometry=diff_phot,
                current_process=self._process_spec,
                parent_path=self.path,
            )
            task_id = self.queue.add_task(
                phot_single.run,
                kwargs={"name": process_name, "difference_photometry": diff_phot, "overwrite": overwrite},
                gpu=False,
                task_name=process_name,
            )
            task_ids.append(task_id)
        self.queue.wait_until_task_complete(task_ids)

    def _run_sequential(self, overwrite=True) -> None:
        """Process images sequentially."""
        for i, image in enumerate(self.input_images):
            single_config = self.config_node.extract_single_image_config(i)
            diff_phot = self._process_spec is DIFFERENCE_PHOTOMETRY_SPEC
            PhotometrySingle(
                single_config,
                logger=self.logger,
                ref_cat_type=self.ref_cat_type,
                total_image=len(self.input_images),
                difference_photometry=diff_phot,
                reset_count=i == 0,
                current_process=self._process_spec,
                parent_path=self.path,
            ).run(overwrite=overwrite)

            self.update_progress(
                self._process_registry.step_progress(self._process_spec, i + 1, len(self.input_images)),
                f"{self._photometry_mode}-{i}/{len(self.input_images)}",
            )

    def _run_threaded(self, overwrite=True) -> None:
        """Frames on FRAME_THREADS threads; one lock serializes all but trail search and SExtractor."""
        lock = threading.Lock()

        def _run(single):
            with lock:
                single.run(overwrite=overwrite)

        pool = ThreadPoolExecutor(max_workers=FRAME_THREADS)
        try:
            futures = []
            for i in range(len(self.input_images)):
                with lock:
                    single = PhotometrySingle(
                        self.config_node.extract_single_image_config(i),
                        logger=self.logger,
                        ref_cat_type=self.ref_cat_type,
                        total_image=len(self.input_images),
                        difference_photometry=self._process_spec is DIFFERENCE_PHOTOMETRY_SPEC,
                        reset_count=i == 0,
                        current_process=self._process_spec,
                        parent_path=self.path,
                        frame_lock=lock,
                    )
                futures.append(pool.submit(_run, single))
            for i, future in enumerate(futures):
                future.result()
                with lock:
                    self.update_progress(
                        self._process_registry.step_progress(self._process_spec, i + 1, len(self.input_images)),
                        f"{self._photometry_mode}-{i}/{len(self.input_images)}",
                    )
        finally:
            pool.shutdown(cancel_futures=True)


class PhotometrySingle:
    """
    Class for performing photometry on a single astronomical image.

    Handles the complete photometry pipeline for one image, including:
    - Source extraction
    - Reference catalog matching
    - Zero point calculation
    - Header updates
    """

    _id_counter = itertools.count(1)

    def __init__(
        self,
        # image: str,
        config_node: ConfigNode,
        logger: Logger = None,
        name: Optional[str] = None,
        ref_cat_type: str = "GaiaXP",
        total_image: int = 1,
        check_filter=True,
        difference_photometry=False,
        reset_count=False,
        current_process: Optional[ProcessSpec] = None,
        parent_path=None,
        frame_lock: Optional[threading.Lock] = None,
    ) -> None:
        """Initialize PhotometrySingle instance."""

        if reset_count:
            type(self)._id_counter = itertools.count(1)

        # if config_node is a SciProcConfiguration
        if hasattr(config_node, "node"):
            config_node = config_node.node

        self.config_node = config_node
        self._id = f"{next(type(self)._id_counter)}/{total_image}"
        self.logger = logger or self._setup_logger(config_node)
        if total_image > 1:  # frame k of N on every line; a lone image (coadd photometry) needs no tag
            self.logger = self.logger.tagged(f"[{self._id}]")
        self.ref_cat_type = ref_cat_type
        # self.image = os.path.join(self.config.path.path_processed, image)
        # self.input_image = image
        current_process = current_process or (
            DIFFERENCE_PHOTOMETRY_SPEC if difference_photometry else SINGLE_PHOTOMETRY_SPEC
        )
        self.phot_conf = getattr(self.config_node, current_process.config_section)
        self.input_image = collapse(self.phot_conf.input_images, raise_error=True)
        self.logger.debug(f"input_image: {self.input_image}")
        self.logger.debug(f"=" * 100)
        self.image_info = ImageInfo.parse_image_header_info(self.input_image, logger=self.logger)
        self.name = name or os.path.basename(self.input_image)
        self.logger.debug(f"{self.name}: ImageInfo: {self.image_info}")
        self.phot_header = PhotometryHeader(self.image_info)  # mind its update structure
        self.phot_header.AUTHOR = getpass.getuser()
        self.phot_header.flux_calibration.REFCAT = self.ref_cat_type
        self.logger.debug(f"{self.name}: self.phot_header at PhotometrySingle.__init__(): {self.phot_header}")

        self.path = (
            parent_path.replace(input=self.input_image)
            if parent_path is not None
            else PathHandler(
                self.input_image,
                is_pipeline=self.config_node.settings.is_pipeline,
                is_too=self.config_node.settings.is_too,
                config_file=self.config_node.info.file,
            )
        )
        self.path_tmp = self.path.photometry.tmp_dir

        self._trust_header_seeing = difference_photometry
        self._trust_header_zp = difference_photometry
        self._difference_photometry = difference_photometry
        self._check_filter = check_filter and not difference_photometry
        self._sciproc_rejection_process_name = current_process.name
        self._single_frame = self._sciproc_rejection_process_name == SINGLE_PHOTOMETRY_SPEC.name
        self._reject_reason = None
        self._frame_lock = frame_lock

    @contextmanager
    def _frame_lock_released(self):
        """Frame lock released around external work."""
        if self._frame_lock is None:
            yield
            return
        self._frame_lock.release()
        try:
            yield
        finally:
            self._frame_lock.acquire()

    def _setup_logger(self, config: Any) -> Any:
        """Initialize logger instance."""
        if hasattr(config, "logger") and config.logger is not None:
            return config.logger
        else:
            from ..services.logger import Logger

            return Logger(name="7DT pipeline logger", slack_channel="pipeline_report")

    # @classmethod
    # def from_file(cls, image: str) -> Optional["PhotometrySingle"]:
    #     """Create instance from single image file."""
    #     path = Path(image)
    #     if not path.is_file():
    #         print("The file does not exist.")
    #         return None
    #     working_dir = str(path.parent.absolute())
    #     config = Configuration.base_config(working_dir)
    #     image = path.parts[-1]
    #     return cls(image, config, name="user-input")

    def run(self, overwrite=True) -> None:
        """
        Execute complete photometry pipeline for single image.

        Performs the following steps:
        1. Loads reference catalog
        2. Calculates the seeing
        3. Runs source extraction
        4. Matches detected sources with reference catalog
        5. Calculates zero point corrections
        6. Updates image header
        7. Writes photometry catalog

        Times the complete process and performs memory cleanup after completion.
        """
        try:
            start_time = time.time()
            self.logger.info(f"Start 'PhotometrySingle' for the image {self.name}")
            self.logger.debug(f"{'=' * 13} {os.path.basename(self.input_image)} {'=' * 13}")
            if not self._trust_header_zp:
                # this run's zero-point star count, or nothing: never the header's
                self.phot_header.flux_calibration.STDNUMB = None

            # use_header_seeing = not overwrite or self._trust_header_seeing
            use_header_seeing = self._trust_header_seeing
            self.calculate_seeing(use_header_seeing=use_header_seeing, overwrite=overwrite)
            obs_src_table = self.photometry_with_sextractor(overwrite=overwrite)
            if self._single_frame or self._difference_photometry:
                phot_utils.rename_flux_radius_columns(obs_src_table)
                mesh = self.measure_sky(overwrite=overwrite, catalog=obs_src_table)
                annulus = self._single_frame and phot_utils.local_backphoto(self.phot_conf)
                level = np.full(len(obs_src_table), np.nan)
                if mesh is not None:
                    level = phot_utils.mesh_at_sources(obs_src_table, mesh)
                    referred = np.asarray(obs_src_table["BACKGROUND_ANNULUS"], float) if annulus else level
                    phot_utils.refer_to_sky_level(
                        obs_src_table, self.phot_header.flux_calibration.nominal_apertures, referred
                    )
                    self.phot_header.background.BACKPHOT = BACKPHOT_ANNULUS if annulus else BACKPHOT_PIPEMESH
                elif annulus:
                    local_sky.no_annulus_sky(obs_src_table)
                obs_src_table["BACKGROUND_MESH"] = level
            elif phot_utils.local_backphoto(self.phot_conf) and self._coadd_annulus_sky(obs_src_table):
                phot_utils.refer_to_sky_level(
                    obs_src_table,
                    self.phot_header.flux_calibration.nominal_apertures,
                    np.asarray(obs_src_table["BACKGROUND_ANNULUS"], float),
                )
                self.phot_header.background.BACKPHOT = BACKPHOT_ANNULUS
            elif phot_utils.local_backphoto(self.phot_conf):
                local_sky.no_annulus_sky(obs_src_table)

            if self._check_filter:
                self.logger.info("Performing filter check")
                filters_to_check = get_key(self.phot_conf, "filters_to_check") or ALL_FILTERS
                nightdate = self.path.name.nightdate
                if SECOND_FILTER_ADDITION_NIGHTDATE and nightdate and nightdate < SECOND_FILTER_ADDITION_NIGHTDATE:
                    filters_to_check = [f for f in filters_to_check if f not in SECOND_FILTERS]
                obs_src_table = self.add_matched_reference_catalog(obs_src_table, filters=filters_to_check)
                zp_src_table = self.get_zp_src_table(obs_src_table)

                temp_headers = {}
                self.logger.debug(f"Starting filter check for {filters_to_check}")
                for i, filt in enumerate(filters_to_check):
                    temp_phot_header = PhotometryHeader()  # PEEING None -> ZP_AUTO only
                    temp_phot_header = self.calculate_zp(
                        zp_src_table, filt=filt, phot_header=temp_phot_header, save_plots=False
                    )
                    # a candidate without a zero point would shift dicts_to_lists' labels
                    if temp_phot_header is not None and temp_phot_header.flux_calibration.aperture_info:
                        temp_headers[filt] = temp_phot_header
                        self.logger.debug(f"Filter check photometry for {filt} is completed")

                # save the photometry result for the filename filter as default
                self.calculate_zp(zp_src_table)  # uses self.phot_header below
                self.add_calibrated_columns(obs_src_table)

                # if inferred filter is different, save it to header and catalog, too
                inferred_filter = self.determine_filter(temp_headers)
                if inferred_filter not in (self.image_info.filter, CLEAR_FILTER):
                    self.logger.info(f"Saving {inferred_filter} photometry to catalog too")
                    inferred_phot_header = temp_headers[inferred_filter]
                    self.add_calibrated_columns(obs_src_table, filt=inferred_filter, phot_header=inferred_phot_header)
                    # self.update_image_header(inferred_phot_header)  # namespace collision
                self.measure_color_term(zp_src_table)
                self.filter_check_verdict()
                # update header after filter inference so INF_FILT is persisted
                self.update_image_header()

            else:
                self.logger.info("Skipping filter check")
                # zp_src_table = self.get_zp_src_table(obs_src_table)
                # obs_src_table = self.add_matched_reference_catalog(zp_src_table)
                if not self._trust_header_zp:
                    obs_src_table = self.add_matched_reference_catalog(obs_src_table)
                    zp_src_table = self.get_zp_src_table(obs_src_table)
                    self.calculate_zp(zp_src_table)

                self.add_calibrated_columns(obs_src_table)

                if not self._trust_header_zp:
                    self.update_image_header()

            self.write_catalog(obs_src_table)
            # off the written catalog, the one ImCoadd will re-read
            if not self._single_frame and not self._difference_photometry:
                self.measure_sky(overwrite=overwrite)
            if not self._difference_photometry:
                # a frame without sky keeps its ZP and SANITY, depth undefined; set self._reject_reason here to reject
                background = self.phot_header.background
                if not self.phot_header.finalize(self._single_frame) and background.sky:
                    self.logger.warning(f"No depth: BACKSIG {background.BACKSIG} is not positive; UL_n undefined")
                self.update_image_header()
            else:
                update_padded_header_smart(
                    self.input_image, {"BACKPHOT": self.phot_header.background.cards["BACKPHOT"]}
                )

            self.logger.debug(MemoryMonitor.log_memory_usage)
            self.logger.info(
                f"'PhotometrySingle' is completed for the image {self.name}"
                f" in {time_diff_in_seconds(start_time)} seconds"
            )
        except Exception as e:  # whatever failed, the frame is not deliverable: SANITY=False and the run goes on
            if (
                ENSURE_DB
                and isinstance(e, (DatabaseError, psycopg.Error))
                and self.config_node.settings.is_pipeline
                and not self.config_node.settings.is_too
            ):
                raise DatabaseError(f"PhotometrySingle {self.name}: {e}") from e
            # null the ZP cards this or a previous run left; SANITY=False below
            self.phot_header.flux_calibration.clear()
            if not self._difference_photometry:
                self.phot_header.finalize(self._single_frame)
            self.update_image_header()
            self.logger.warning(
                f"PhotometrySingle rejected the image {self.name}: {str(e)}; the run continues with the other input_images.",
                e,
                exc_info=not isinstance(e, NotEnoughSourcesError),  # the unexpected ones keep their traceback
            )
            return

    def run_source_catalog(self, overwrite=True) -> None:
        """WhiteCatalog only"""
        start_time = time.time()
        self.logger.info(f"Start source catalog for the image {self.name}")
        obs_src_table = self.photometry_with_sextractor(overwrite=overwrite)
        self.write_catalog(obs_src_table)
        self.logger.info(
            f"Source catalog is completed for the image {self.name} in {time_diff_in_seconds(start_time)} seconds"
        )

    def calculate_seeing(
        self, phot_header: PhotometryHeader = None, use_header_seeing: bool = False, overwrite=False
    ) -> None:
        """
        Calculate seeing conditions from stellar sources in the image.

        Uses source extraction to identify stars and calculate median FWHM,
        ellipticity, and elongation values stored by self.phot_header.

        Args:
            low_mag_cut: Lower magnitude limit for star selection
        """

        phot_header = phot_header or self.phot_header
        basic = phot_header.basic_sextractor

        if use_header_seeing:
            if self.image_info.has_psf_stats_from_photometry:
                basic.SEEING = self.image_info.SEEING
                basic.PEEING = self.image_info.PEEING
                basic.ELLIP = self.image_info.ELLIP
                basic.ELONG = self.image_info.ELONG
                self.logger.debug(f"Trusting seeing/peeing from the header")
                self.logger.debug(f"SEEING     : {basic.SEEING:.3f} arcsec")
                self.logger.debug(f"PEEING     : {basic.PEEING:.3f} pixel")
            elif self.image_info.has_psf_stats_from_astrometry:
                basic.SEEING = self.image_info.SEEINGMN
                basic.PEEING = self.image_info.PEEINGMN
                basic.ELLIP = self.image_info.ELLIPMN
                basic.ELONG = self.image_info.ELONGMN
                self.logger.debug(f"Trusting seeing/peeing from the header")
                self.logger.debug(f"SEEING     : {basic.SEEING:.3f} arcsec")
                self.logger.debug(f"PEEING     : {basic.PEEING:.3f} pixel")
                return
            elif not self._trust_header_seeing:
                self.logger.warning(
                    "No PSF stats from astrometry. Using sextractor to calculate seeing.", PreviousStageError
                )
            else:
                self.logger.error("No PSF stats from astrometry and can't recompute seeing.", PreviousStageError)
                raise self.logger.process_error.PreviousStageError(
                    "No PSF stats from astrometry and can't recompute seeing."
                )

        # config_seeing = get_key(self.config.qa, "seeing")
        # config_ellipticity = get_key(self.config.qa, "ellipticity")
        # if config_seeing and config_ellipticity:
        #     self.logger.debug(f"Using seeing, ellipticity, and pa from the config")
        #     phot_header.seeing = config_seeing
        #     phot_header.ellipticity = config_ellipticity  # 1 - b/a
        #     phot_header.elongation = 1 / (1 - config_ellipticity)  # a/b

        if basic.SEEING is None:
            prep_cat = self.path.photometry.prep_catalog
            self.logger.debug(f"(photometry) prep_cat: {prep_cat}")

            # load astrometry prep cat if it exists
            astrometry_prep_cat = self.path.astrometry.factory.catalog
            self.logger.debug(f"astrometry_prep_cat: {astrometry_prep_cat}")
            if os.path.exists(astrometry_prep_cat):
                self.logger.debug(f"Creating symlink: {astrometry_prep_cat} -> {prep_cat}")
                force_symlink(astrometry_prep_cat, prep_cat)

            if os.path.exists(prep_cat):
                self.logger.info("Calculating seeing from a pre-existing 'prep' catalog")
                self.logger.debug(f"Loading prep catalog: {prep_cat}")
                if prep_cat.endswith(".fits"):
                    obs_src_table = Table.read(prep_cat, hdu=2, format="fits")
                elif prep_cat.endswith(".cat"):
                    obs_src_table = Table.read(prep_cat, format="ascii.sextractor")
                else:
                    raise ValueError(f"Invalid catalog format: {prep_cat}")
            else:
                obs_src_table = self._run_sextractor(sex_preset="prep", fits_ldac=True, overwrite=overwrite)

            post_match_table = self.add_matched_reference_catalog(obs_src_table)
            self.logger.debug(f"Filtering source catalog for seeing calculation")
            post_match_table = self.filter_catalog(post_match_table, snr_cut=False, low_mag_cut=11.75)

            if len(post_match_table) == 0:
                self.logger.error(
                    f"No star-like sources found. Skipping photometry. Check the catalog: {prep_cat}",
                    NotEnoughSourcesError,
                )
                raise self.logger.process_error.exception(NotEnoughSourcesError)
                return

            basic.SEEING = np.median(post_match_table["FWHM_WORLD"] * 3600)
            if not basic.SEEING > 0:  # a 1-3 star median on a mis-solved frame; SExtractor refuses the apertures
                raise self.logger.process_error.exception(NotEnoughSourcesError)(
                    f"Unphysical seeing {basic.SEEING:.3f} arcsec from {len(post_match_table)} star-like sources"
                )
            basic.PEEING = basic.SEEING / self.image_info.pixscale
            basic.ELLIP = round(np.median(post_match_table["ELLIPTICITY"]), 6)
            basic.ELONG = round(np.median(post_match_table["ELONGATION"]), 6)

            self.logger.debug(f"{len(post_match_table)} Star-like Sources Found")

        self.logger.debug(f"SEEING     : {basic.SEEING:.3f} arcsec")
        self.logger.debug(f"ELONGATION : {basic.ELONG:.3f}")
        self.logger.debug(f"ELLIPTICITY: {basic.ELLIP:.3f}")

        return

    def _load_ref_catalog(self, filters=None) -> None:
        """
        Load reference catalog for photometric calibration.

        Handles both standard and corrected GaiaXP catalogs.
        Creates new catalog if it doesn't exist by parsing Gaia data.
        """
        # ref_ris_dir = get_key(self.config_node.photometry, "path.ref_ris_dir") or self.path.photometry.get_ref_cat(self.ref_catalog)

        predefined_ref_cat = get_key(self.phot_conf, "ref_cat")
        if predefined_ref_cat:
            ref_cat = predefined_ref_cat
        else:
            ref_cat = self.path.photometry.get_ref_cat(self.image_info.obj, ref_cat_type=self.ref_cat_type)

        self.logger.debug(f"Using photometric reference catalog: {ref_cat}")

        if is_ris_tile(self.image_info.obj) and os.path.exists(ref_cat):
            ref_src_table = Table.read(ref_cat)
        else:  # generate the ref_cat on the fly

            target_coord = SkyCoord(self.image_info.racent, self.image_info.decent, unit="deg")
            ref_src_table = phot_utils.aggregate_tile_refcats(
                target_coord,
                lambda tile: self.path.photometry.get_ref_cat(tile, ref_cat_type=self.ref_cat_type),
                query_radius=QUERY_RADIUS,
            )
            if not len(ref_src_table):
                raise self.logger.process_error.PrerequisiteNotMetError(
                    f"No RIS tile reference catalog near {self.image_info.obj} "
                    f"({self.image_info.racent:.3f}, {self.image_info.decent:.3f})."
                )
            self.logger.info(f"Reference catalog aggregated from the RIS tile catalogs for {self.image_info.obj}")
            self.logger.debug(f"ref_src_table[:5]:\n{ref_src_table[:5].pprint(max_width=150)}")

            # ref_src_table.write(ref_cat, overwrite=True)  # let's not do this.
            # 1) creates confusion for moving targets
            # 2) needs lock files under parallelization
            # 3) better not modify the requisite dir in runtime
            # TODO: maybe save it in factory (tmp_dir) for debug?

        filters = filters or [self.image_info.filter]
        synthetic_ref_mag_keys = [f"mag_{filt}" for filt in filters]

        self.gaia_columns = ["source_id", "ra", "dec", "bp_rp", "phot_g_mean_mag"]

        for col in synthetic_ref_mag_keys:
            if col not in ref_src_table.colnames:
                if col == self.image_info.filter:
                    self.logger.error(f"Column {col} not found in reference catalog", KeyError)
                    raise self.logger.process_error.exception(KeyError)
                else:
                    self.logger.warning(f"Column {col} not found in reference catalog", KeyError)
                self.logger.debug(f"Reference catalog: {ref_src_table.colnames}")
            else:
                self.gaia_columns.append(col)

        return ref_src_table[self.gaia_columns]

    def add_matched_reference_catalog(
        self,
        obs_src_table,
        filters=None,
    ) -> Table:
        """
        Adds reference source columns to obs_src_table
        by matches detected sources with reference catalog.

        Applies proper motion corrections and performs spatial matching.

        Returns:
            Table of detections with reference columns appended.
        """

        self.logger.debug("Loading reference catalog.")
        ref_src_table = self._load_ref_catalog(filters=filters)

        self.logger.debug("Matching sources with reference catalog.")
        r = MATCH_RADIUS * u.arcsec
        # left join as the final catalog must contain all detections in the image
        post_match_table = match_two_catalogs(obs_src_table, ref_src_table, x1="ra", y1="dec", radius=r, join="left")

        self.logger.info(
            f"Reference columns appended to {len(post_match_table)} detections "
            f"with left join (r = {r.to_value(u.arcsec):.3f} arcsec)"
        )
        if len(post_match_table) == 0:
            self.logger.error(
                "No science detections are available for reference matching.",
                NotEnoughSourcesError,
            )
            raise self.logger.process_error.exception(NotEnoughSourcesError)

        return post_match_table

    def filter_catalog(
        self,
        table: Table,
        snr_cut: Union[float, bool] = 20,
        low_mag_cut: Union[float, bool] = None,
        high_mag_cut: Union[float, bool] = None,
        phot_header: PhotometryHeader = None,
    ):
        """
        Filters matches based on separation, signal-to-noise, and magnitude limits.

        Args:
            snr_cut: Signal-to-noise ratio cut for filtering
            low_mag_cut: Lower magnitude limit
            high_mag_cut: Upper magnitude limit

        Returns:
            Table of sources meeting all criteria
        """
        self.logger.debug(f"Catalog to be filtered has {len(table)} rows and columns: {table.colnames}")
        self.logger.debug(
            f"Filtering catalog with snr_cut: {snr_cut}, low_mag_cut: {low_mag_cut}, high_mag_cut: {high_mag_cut}"
        )
        low_mag_cut = low_mag_cut or REF_MAG_LOWER
        high_mag_cut = high_mag_cut or REF_MAG_UPPER

        phot_header = phot_header or self.phot_header

        phot_header.flux_calibration.MAGLOW = low_mag_cut
        phot_header.flux_calibration.MAGUP = high_mag_cut

        # Copy the original table to avoid mutation
        post_match_table = table.copy()

        post_match_table["within_ellipse"] = phot_utils.is_within_ellipse(
            np.array(post_match_table["X_IMAGE"], dtype=np.float32),
            np.array(post_match_table["Y_IMAGE"], dtype=np.float32),
            self.image_info.xcent,
            self.image_info.ycent,
            PHOTFRACTION * self.image_info.naxis1 / 2,
            PHOTFRACTION * self.image_info.naxis1 / 2,  # originally naxis2, changed to circle
        )

        post_match_table = phot_utils.filter_table(post_match_table, "FLAGS", 0)
        post_match_table = phot_utils.filter_table(post_match_table, "within_ellipse", True)

        ref_mag_key = self.image_info.ref_mag_key
        if ref_mag_key not in post_match_table.colnames:
            raise self.logger.process_error.PrerequisiteNotMetError(
                f"Required column '{ref_mag_key}' not found in table (prerequisite not met). "
                f"Available columns: {list(post_match_table.colnames)}."
            )

        ref_mag_column = post_match_table[ref_mag_key]
        matched_mask = ~np.ma.getmaskarray(ref_mag_column)
        matched_mask &= np.isfinite(np.ma.asarray(ref_mag_column, dtype=float).filled(np.nan))
        matched_count = int(np.count_nonzero(matched_mask))
        self.logger.debug(
            f"Usable reference matches for '{ref_mag_key}': {matched_count}/{len(post_match_table)} detections"
        )
        if matched_count == 0:
            raise self.logger.process_error.exception(NoReferenceSourceError)(
                f"No usable reference sources found for '{ref_mag_key}' after reference matching."
            )
        post_match_table = post_match_table[matched_mask]

        if low_mag_cut:
            post_match_table = phot_utils.filter_table(post_match_table, ref_mag_key, low_mag_cut, method="lower")

        if high_mag_cut:
            post_match_table = phot_utils.filter_table(post_match_table, ref_mag_key, high_mag_cut, method="upper")

        if snr_cut:
            post_match_table = phot_utils.filter_table(post_match_table, "SNR_AUTO", snr_cut, method="lower")

        return post_match_table

    def photometry_with_sextractor(self, overwrite=False) -> None:
        """
        Run source extraction on the image.

        Configures and executes SExtractor with appropriate parameters
        based on seeing conditions and image characteristics.
        """
        self.logger.info(f"Start source extractor (sextractor)")

        satur_level = self.image_info.satur_level * self.phot_conf.satur_margin
        self.logger.debug(f"Saturation level with margin {1 - self.phot_conf.satur_margin}: {satur_level}")

        self.logger.debug("Setting apertures for photometry.")
        sex_options = phot_utils.get_sex_options(
            self.input_image,
            self.phot_conf,
            egain=self.image_info.egain,
            peeing=self.phot_header.basic_sextractor.PEEING,
            pixscale=self.image_info.pixscale,
            satur_level=satur_level,
        )
        self.phot_header.background.BACKPHOT = (
            BACKPHOT_PIPEMESH if sex_options.get("-BACK_TYPE") == "MANUAL" else BACKPHOT_UNCORR
        )

        # If hot pixels are present, do not convolve the image
        # if not self.image_info.bpx_interp:
        #     self.logger.debug("Hot pixels present. Skip SEx conv.")
        #     sex_options["-FILTER"] = "N"
        bad_pixels = None
        if not self.image_info.bpx_interp:  # uninterpolated hot pixels are zero-weighted, never hidden by FILTER N
            if not self._single_frame:
                raise self.logger.process_error.PreviousStageError(
                    f"{self.input_image} has no INTERP card; only a single frame's bad pixels can be zero-weighted"
                )
            try:
                bad_pixels = phot_utils.detector_bad_pixels(self.input_image)
            except Exception as e:
                raise self.logger.process_error.MasterFrameNotFoundError(
                    f"No bad-pixel mask to zero-weight the uninterpolated {self.input_image}: {e}"
                ) from e
            self.logger.debug(f"Zero-weighting {int(bad_pixels.sum())} detector bad pixels for SExtractor")

        # run sextractor with 'main' preset
        with ExitStack() as stack:
            satellite_options = self.phot_conf.satellite_mask
            detect_trails = (
                self._single_frame
                and satellite_options["enabled"]
                and self.phot_header.NTRAILPX != 0
                and not external.sextractor_output_reusable(self.path.photometry.main_catalog, overwrite=overwrite)
            )
            if detect_trails or bad_pixels is not None:
                with self._frame_lock_released():
                    ntrailpx, weight_options = stack.enter_context(
                        phot_utils.sextractor_zero_weight(
                            self.input_image,
                            satellite_options if detect_trails else None,
                            bad_pixels=bad_pixels,
                            skysig=self.phot_header.background.BACKSIG or self.phot_header.basic_sextractor.SKYSIG,
                            psf_fwhm=self.phot_header.basic_sextractor.PEEING,
                            weight_image=sex_options.get("-WEIGHT_IMAGE"),
                            logger=self.logger,
                        )
                    )
                if detect_trails:
                    self.phot_header.NTRAILPX = ntrailpx
                sex_options.update(weight_options)
            obs_src_table = self._run_sextractor(
                sex_preset="main",
                sex_options=sex_options,
                overwrite=overwrite,
            )

        # add snr columns
        self.logger.debug("Adding columns to the sextracted table")
        suffixes = [key.replace("FLUXERR_", "") for key in obs_src_table.keys() if "FLUXERR_" in key]
        for suffix in suffixes:
            obs_src_table[f"SNR_{suffix}"] = obs_src_table[f"FLUX_{suffix}"] / obs_src_table[f"FLUXERR_{suffix}"]

        return obs_src_table

    def measure_sky(
        self, overwrite: bool = True, phot_header: PhotometryHeader = None, catalog: Table | None = None
    ) -> Any:
        """Re-derive the sky level and noise on the pixels the source mask leaves, and record the fraction used.

        Below ``imcoadd.background.dequantize_background_below`` ADU of SKYVAL (the steppy regime, where the box median snaps to the ADC
        lattice and MMM triples the snap) an 'mmm' mesh is fitted on the dequantized copy, exactly as ImCoadd's detector-grid fit
        gates it on the same key; the copy is convolved once and used only for the mesh. BACKSIG and the residual
        cards are measured on the frame itself against that mesh."""
        from ..imcoadd.utils import (
            DEQUANT_KERNEL,
            background_mesh,
            build_source_mask,
            mesh_peak,
            noise_autocovariance,
            rts_clip_floor,
            source_ellipses_on_frame,
            dequantize,
        )
        from ..imcoadd.background_qa import (
            measure_background_residuals,
            mean_offset,
            sigma_quantiles,
            RESIDUAL_KEYS,
            RESIDUAL_BOX_SIZE,
        )
        from dataclasses import replace

        phot_header = phot_header or self.phot_header
        basic, background = phot_header.basic_sextractor, phot_header.background
        if (
            not self._single_frame
            and not self._difference_photometry
            and not overwrite
            and background.BACKSIG is not None
            and background.SRCFRAC is not None
            and background.BACKSCL == RESIDUAL_BOX_SIZE
            and all(getattr(background, key.upper()) is not None for key in RESIDUAL_KEYS)
            and background.covariance_complete
            and self._acf_current()
        ):
            self.logger.debug("Off-source sky already on the frame; keeping it")
            background.sky = background.covariance = True
            return
        if not basic.SKYSIG:
            self.logger.warning("No SKYSIG to set the mask threshold with; skipping the off-source sky measurement")
            return
        start_time = time.time()
        if catalog is None:
            catalog = self.path.photometry.final_catalog
        data, header = fits.getdata(self.input_image, header=True, memmap=False)
        data = np.ascontiguousarray(data, dtype=np.float32)
        # the identity-WCS call is what recovers B_IMAGE from ELLIPTICITY; main.param comments B_IMAGE out
        ellipses = source_ellipses_on_frame(catalog, header, header, logger=self.logger)
        if ellipses is None:
            self.logger.warning(f"The catalog of {self.name} lacks the ellipse columns; no off-source sky measured")
            return
        sources = build_source_mask(ellipses, data.shape, skysig=basic.SKYSIG, logger=self.logger)
        # no_data = data == 0  # dead columns and overscan; a single carries no reprojection padding
        no_data = ~np.isfinite(data)  # an exact 0 is sky on a single (k = 0 raw ADU above bias + dark)
        is_coadd = "IMG00000" in header
        excluded = sources
        if is_coadd:  # uncovered and NaN-filled pixels are the ones no input entered the estimator at
            uncovered = self._coadd_uncovered(header)
            if uncovered is None:
                self.logger.warning("No coverage product to locate filled coadd pixels; no off-source sky measured")
                return
            no_data |= uncovered
        bad = np.zeros(data.shape, dtype=bool)
        if not is_coadd:  # a coadd has no detector bad-pixel mask
            try:
                bpm, bpm_header = fits.getdata(PathHandler.get_bpmask(header), header=True, memmap=False)
                bad = bpm == int(bpm_header.get("BADPIX", 1))
                excluded = sources | bad
                del bpm  # do not hold the full-frame mask through the mesh fit
            except Exception as e:
                self.logger.warning(f"No bad-pixel mask for {self.name} ({e}); sky statistics include bad pixels")
        # the same mesh ImCoadd will fit, so the two stages cannot disagree about what the sky is
        mesh = self.config_node.imcoadd.background
        estimator = str(mesh["estimator"]).strip().lower()
        if estimator not in ("mean", "mmm"):
            raise ValueError(f"Invalid imcoadd.background.estimator: {estimator!r} (expected 'mean' or 'mmm')")
        backfrac = float((~excluded & ~no_data).mean())
        clip_floor = rts_clip_floor(header, self.logger)
        if self._difference_photometry:
            no_data |= data == 0  # ImSubtract's mask_unsubtracted zeroes what the science or the reference lacks
            if header.get("BACKEST") != "MEAN":
                self.logger.info(f"No mean mesh: BACKEST {header.get('BACKEST')}")
                return
            estimator = "mean"
        elif is_coadd and header.get("BACKEST") in ("MEAN", "MMM"):
            estimator = header["BACKEST"].lower()
        elif not is_coadd and estimator == "mean":
            estimator = self._single_estimator(data, excluded | no_data, basic.SKYVAL, mesh, clip_floor)
        dequantized = (
            estimator == "mmm"
            and not is_coadd
            and basic.SKYVAL is not None
            and basic.SKYVAL < float(mesh["dequantize_background_below"])
        )
        ksq = float(np.sum(DEQUANT_KERNEL**2)) if dequantized else 1.0
        nry, nrx = (HOTPANTS_NRY, HOTPANTS_NRX) if self._difference_photometry else (1, 1)
        meshes = []
        try:
            for region in phot_utils.hotpants_regions(data.shape, nry, nrx):
                fitted = background_mesh(
                    (dequantize(data) if dequantized else data)[region],
                    mask=excluded[region],
                    coverage_mask=no_data[region],
                    box_size=mesh["box_size"],
                    filter_size=mesh["filter_size"],
                    exclude_percentile=mesh["exclude_percentile"],
                    estimator=estimator,
                    clip_floor=clip_floor,
                    logger=self.logger,
                )
                meshes.append((region, fitted))
        except (
            ValueError
        ) as e:  # no mesh box survives the source mask: a crowded field has no off-source sky to publish
            self.logger.warning(f"Off-source sky not measured: {e}")
            return
        if self._difference_photometry:  # a residual image has no sky of its own to publish
            return meshes
        background.BACKVAL = float(fitted.background_median)
        background.BACKEST = header.get("BACKEST") if is_coadd else estimator.upper()
        background.DEQUANT, background.BACKKSQ = dequantized, round(ksq, 5)
        background.BACKFRAC = round(backfrac, 4)
        background.SRCFRAC = round(float(sources.mean()), 4)
        background.BACKPEAK, background.BACKPKSN = (round(v, 4) if np.isfinite(v) else None for v in mesh_peak(fitted))
        coverage = ~no_data
        residual = data if is_coadd else data - fitted.background
        sky_noise = data - fitted.background if is_coadd else residual  # blank sky about BACKSIG's own mesh
        maxlag = 0
        if not self._single_frame:
            # exact-weight apertures overlap out to ceil(diameter) px per axis, so the window spans the largest aperture
            diameters = [b.get("value") or 0.0 for b in phot_header.flux_calibration.aperture_info.values()]
            maxlag = max(16, int(np.ceil(max(diameters))) if diameters else 0)
        stats = {}
        autocov = noise_autocovariance(
            sky_noise,
            mask=excluded | ~coverage,
            box_size=mesh["box_size"],
            maxlag=maxlag,
            exclude_percentile=mesh["exclude_percentile"],
            stats=stats,
            logger=self.logger,
            clip_floor=clip_floor,
        )
        del sky_noise
        if autocov is None:
            self.logger.warning("Off-source sky not measured: no mesh box keeps enough blank sky for its noise")
            return
        background.BACKSIG = float(np.sqrt(autocov[maxlag, maxlag]))
        result = measure_background_residuals(
            residual,
            exclude=excluded,
            coverage=coverage,
            mesh_box=mesh["box_size"],
        )
        reference = self._noise_reference(header, fitted, is_coadd)
        if reference is None:
            self.logger.warning("No noise reference (EGAIN; INEGAIN and INSKY on a coadd): BACKOFF not measured")
        else:
            backoff, kind = mean_offset(
                residual, excluded | ~coverage, sigmas=sigma_quantiles(header), logger=self.logger, **reference
            )
            result = replace(result, backoff=round(float(backoff), 4), backnref=kind)
        for key in RESIDUAL_KEYS:
            setattr(background, key.upper(), getattr(result, key))
        background.BACKREF = "COADD" if is_coadd else "MODEL"
        background.sky = True
        self.logger.debug(f"Residual sky ({background.BACKREF}): {result}")
        if not self._single_frame:
            self._measure_sky_covariance(phot_header, autocov, stats, header if is_coadd else None)
        self.logger.info(
            f"Off-source sky: BACKVAL {background.BACKVAL:.3f}, BACKSIG {background.BACKSIG:.3f} on "
            f"{100 * background.BACKFRAC:.1f}% of the frame, {100 * background.SRCFRAC:.1f}% source-masked "
            f"(SExtractor SKYVAL {basic.SKYVAL}, "
            f"SKYSIG {basic.SKYSIG}) in {time_diff_in_seconds(start_time)} seconds"
        )
        if self._single_frame and estimator == "mean" and phot_utils.local_backphoto(self.phot_conf):
            aperture_radius = phot_header.flux_calibration.nominal_apertures["APER_5"][0] / 2
            local_sky.annulus_sky(catalog, ellipses, data, bad, basic.SKYSIG, clip_floor, aperture_radius, self.logger)
        return meshes if estimator == "mean" else None

    def _single_estimator(self, data, mask, skyval, mesh, clip_floor) -> str:
        """A single's mesh estimator under 'mean': 'mean' when R = D / D0 < ESTIMATOR_MAX_R, else 'mmm'."""
        from ..imcoadd.utils import dequantize

        if skyval is None or skyval <= 0:
            self.logger.info(f"Estimator MMM: SKYVAL {skyval} is not positive")
            return "mmm"
        mmm_data = dequantize(data) if skyval < float(mesh["dequantize_background_below"]) else data
        gap, nbox = phot_utils.mean_mmm_gap(
            data, mmm_data, mask, mesh["box_size"], mesh["exclude_percentile"], clip_floor, self.logger
        )
        if nbox < ESTIMATOR_MIN_BOXES:
            self.logger.info(f"Estimator MMM: {nbox} mesh boxes survive, fewer than {ESTIMATOR_MIN_BOXES}")
            return "mmm"
        d0 = phot_utils.noise_only_gap(skyval)
        estimator = "mean" if gap / d0 < ESTIMATOR_MAX_R else "mmm"
        self.logger.info(
            f"Estimator {estimator.upper()}: D {gap:.3f}, D0 {d0:.3f}, R {gap / d0:.3f} on {nbox} mesh boxes"
        )
        return estimator

    def _coadd_uncovered(self, header) -> np.ndarray | None:
        """Uncovered coadd pixels: NUSED == 0, else weight not positive; None when filled pixels cannot be located."""
        counts = self.path.imcoadd.factory.coadd_counts_image
        if os.path.exists(counts):
            with fits.open(counts, memmap=True) as hdul:
                if "NUSED" in hdul:
                    return hdul["NUSED"].data == 0
        weight = self.path.imcoadd.coadd_weight_image
        if os.path.exists(weight):
            weights = fits.getdata(weight, memmap=False)
            return ~(np.isfinite(weights) & (weights > 0))
        if header.get("NNANFILL", 0) or header.get("NNANEDGE", 0):
            return None
        return np.zeros((header["NAXIS2"], header["NAXIS1"]), dtype=bool)

    def _coadd_annulus_sky(self, catalog: Table) -> bool:
        """Annulus level per source of a MEAN / DYNAMIC coadd, uncovered pixels NaN; False when not measured."""
        from ..imcoadd.utils import rts_clip_floor, source_ellipses_on_frame

        header = fits.getheader(self.input_image)
        if not phot_utils.mean_sky_subtracted(header):
            return False
        uncovered = self._coadd_uncovered(header)
        if uncovered is None:
            self.logger.warning("No coverage product to locate filled coadd pixels; catalog not referred")
            return False
        phot_utils.rename_flux_radius_columns(catalog)
        ellipses = source_ellipses_on_frame(catalog, header, header, logger=self.logger)
        if ellipses is None:
            return False
        data = np.ascontiguousarray(fits.getdata(self.input_image, memmap=False), dtype=np.float32)
        data[uncovered] = np.nan
        aperture_radius = self.phot_header.flux_calibration.nominal_apertures["APER_5"][0] / 2
        local_sky.annulus_sky(
            catalog, ellipses, data, np.zeros(data.shape, dtype=bool), self.phot_header.basic_sextractor.SKYSIG,
            rts_clip_floor(header, self.logger), aperture_radius, self.logger,
        )  # fmt: skip
        return True

    @staticmethod
    def _noise_reference(header, fitted, is_coadd: bool) -> dict | None:
        """Gain, sky levels and taps the BACKOFF reference is built from: a single's own EGAIN at its mesh's level quantiles; a
        coadd's inputs' EGAIN and sky through n_inputs copies of the resampling kernel at the flux scale n EGAIN_in / EGAIN.
        """
        from ..imcoadd.background_qa import coadd_taps, SIGMA_QUANTILES

        if not is_coadd:
            if not header.get("EGAIN"):
                return None
            mesh = np.asarray(fitted.background_mesh, dtype=np.float64)
            levels = np.quantile(mesh[np.isfinite(mesh)], (np.arange(SIGMA_QUANTILES) + 0.5) / SIGMA_QUANTILES)
            return dict(gain=float(header["EGAIN"]), levels=levels)
        gain, sky, egain = header.get("INEGAIN"), header.get("INSKY"), header.get("EGAIN")
        n_inputs = sum(1 for key in header if key.startswith("IMG") and key[3:].isdigit())
        if not (gain and egain and n_inputs) or sky is None:
            return None
        return dict(
            gain=float(gain), levels=[float(sky)], taps=coadd_taps(n_inputs, n_inputs * float(gain) / float(egain))
        )

    def _measure_sky_covariance(self, phot_header: PhotometryHeader, autocov, stats: dict, coadd_header=None) -> None:
        """COV_n from the autocovariance BACKSIG was read off; a warning when it gives no aperture noise."""
        background, flux_calibration = phot_header.background, phot_header.flux_calibration
        half = autocov.shape[0] // 2
        acf = autocov / autocov[half, half]
        try:  # a lag-by-lag median over sub-areas need not be a valid covariance
            factors = {
                bundle["suffix"]: phot_utils.aperture_noise_factor(acf, bundle["value"])
                for bundle in flux_calibration.depth_apertures.values()
            }
        except ValueError as e:
            self.logger.warning(
                f"Sky covariance not measured: {e}; COV_n, UL3_5C and UL5_5C undefined", SkyCovarianceNotMeasuredError
            )
            return
        if coadd_header is not None:
            self._write_acf(autocov, stats["pixels"], stats["sub_areas"], coadd_header["IMAGEID"])
        background.cov.update(factors)
        background.covariance = True
        self.logger.info(
            f"Sky covariance: rho(1,0) {acf[half, half + 1]:+.4f}, rho(0,1) {acf[half + 1, half]:+.4f}, "
            f"from {stats['pixels']} sky pixels in {stats['sub_areas']} sub-areas"
        )

    def _write_acf(self, autocov, npix: int, sub_areas: int, imageid: str) -> None:
        """Coadd's unnormalised sky-noise autocovariance beside it, published atomically."""
        path = PathHandler.acf(self.input_image)
        header = fits.Header()
        header["BUNIT"] = ("adu**2", "Sky-noise autocovariance C(dx,dy)")
        header["IMAGEID"] = (imageid, "Coadd this map was measured on")
        header["ACFNPIX"] = (npix, "Blank-sky pixels the map was measured on")
        header["ACFNSUB"] = (sub_areas, "Sky sub-areas the median was taken over")
        header["COMMENT"] = "C(dx,dy) at pixel (R+1+dx, R+1+dy), R = (NAXIS1-1)/2, dx along NAXIS1"
        tmp = f"{path}.tmp"
        try:
            fits.PrimaryHDU(autocov.astype(np.float32), header=header).writeto(tmp, overwrite=True)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        self.logger.info(f"Sky autocovariance map is written in {os.path.basename(path)}")

    def _acf_current(self) -> bool:
        """A single needs no map; a coadd needs one measured on this version of it."""
        header = fits.getheader(self.input_image)
        if "IMG00000" not in header:
            return True
        path = PathHandler.acf(self.input_image)
        if not os.path.exists(path):
            return False
        acf_header = fits.getheader(path)
        return acf_header.get("IMAGEID") == header.get("IMAGEID") and acf_header.get("ACFNSUB") is not None

    def _run_sextractor(
        self,
        sex_preset: str = "prep",
        sex_options: Optional[Dict] = None,
        output: str = None,
        fits_ldac: bool = False,
        phot_header: PhotometryHeader = None,
        overwrite=False,
        **kwargs,
    ) -> Table:
        """
        Execute SExtractor on the image.

        Args:
            output: Path for output catalog
            prefix: Prefix for temporary files
            sex_options: Additional options for SExtractor
            **kwargs: Additional keyword arguments for SExtractor

        Returns:
            Sextracted Table
        """
        self.logger.info(f"Run source extractor (sextractor) ({sex_preset})")

        if output is None:
            output = getattr(self.path.photometry, f"{sex_preset}_catalog")

        self.logger.debug(f"PhotometrySingle _run_sextractor input image: {self.input_image}")
        self.logger.debug(f"PhotometrySingle _run_sextractor output catalog: {output}")
        self.logger.debug(f"PhotometrySingle _run_sextractor sex_options: {sex_options}")
        self.logger.debug(f"PhotometrySingle _run_sextractor **kwargs: {kwargs}")

        with self._frame_lock_released():
            _, outcome = external.sextractor(
                self.input_image,
                outcat=output,
                sex_preset=sex_preset,
                logger=self.logger,
                sex_options=sex_options,
                return_sex_output=True,
                fits_ldac=fits_ldac,
                overwrite=overwrite,
                **kwargs,
            )

        # self.logger.debug(f"sextractor outcome: {outcome}")  # too long

        if sex_preset == "main":
            phot_header = phot_header or self.phot_header
            background = phot_utils.parse_sex_background(outcome)
            if background is not None:
                phot_header.basic_sextractor.SKYVAL, phot_header.basic_sextractor.SKYSIG = background
            else:
                self.logger.warning("SExtractor emitted no Background/RMS summary; keeping existing sky headers")

        if fits_ldac:
            return Table.read(output, hdu=2)
        return Table.read(output, format="ascii.sextractor")

    def get_zp_src_table(self, obs_src_table: Table, phot_header: PhotometryHeader = None) -> Table:
        """Returns the filtered table of image sources to be compared with the reference catalog for zp calculation"""
        self.logger.debug(f"Filtering source catalog for zp calculation")
        zp_src_table = self.filter_catalog(obs_src_table)
        self.logger.info(
            f"ZP calibration sample: {len(zp_src_table)}/{len(obs_src_table)} detections have a usable "
            f"'{self.image_info.ref_mag_key}' and pass the quality cuts"
        )
        phot_header = phot_header or self.phot_header
        phot_header.flux_calibration.STDNUMB = len(zp_src_table)
        min_stdnumb = (
            MIN_STDNUMB
            if self._difference_photometry
            else qa_criterion("STDNUMB", self._sciproc_rejection_process_name)["value"]
        )
        if len(zp_src_table) < min_stdnumb:
            raise self.logger.process_error.exception(NotEnoughSourcesError)(
                f"{len(zp_src_table)} source(s) remain for ZP calibration after the quality cuts on matched "
                f"reference sources for '{self.image_info.ref_mag_key}'; fewer than {min_stdnumb}: not deliverable"
            )
        return zp_src_table

    def calculate_zp(
        self, zp_src_table: Table, filt: str = None, phot_header: PhotometryHeader = None, save_plots: bool = True
    ) -> PhotometryHeader | None:
        """
        Updates header.aperture_info in-place with zero point and aperture information.
        If header is not provided, uses self.phot_header.
        """

        phot_header = phot_header or self.phot_header

        if filt:
            ref_mag_key = f"mag_{filt}"  # column name in the reference catalog
        else:
            ref_mag_key = self.image_info.ref_mag_key

        if ref_mag_key not in zp_src_table.keys():
            self.logger.warning(
                f"Reference magnitude key {ref_mag_key} not found in the source table; consider adding it. Skipping for now...",
                KeyError,
            )
            return None

        aperture_dict = phot_utils.get_aperture_dict(phot_header.basic_sextractor.PEEING, self.image_info.pixscale)

        for aperture_key in aperture_dict.keys():
            mag_key, magerr_key = phot_utils.get_mag_key(aperture_key)

            # zp for the given aperture
            zps = zp_src_table[ref_mag_key] - zp_src_table[mag_key]
            zperrs = zp_src_table[magerr_key]  # gaia synphot err unavailable; ignored
            # zperrs = phot_utils.rss(zp_src_table[magerr_key], zp_src_table(self.image_info.ref_magerr_key))

            mask = sigma_clip(zps, sigma=2.0).mask

            input_arr = np.array(zps[~mask].value)
            if len(input_arr) == 0:
                self.logger.warning(
                    f"No valid zero point sources found for {filt} {mag_key}. Skipping.", NotEnoughSourcesError
                )
                self.logger.debug(f"input_arr: {input_arr}")
                continue
            zp, zperr = phot_utils.compute_median_nmad(input_arr, normalize=True)

            phot_header.flux_calibration.aperture_info[aperture_key] = {
                "value": aperture_dict[aperture_key][0],
                "COMMENT": aperture_dict[aperture_key][1],
                "suffix": phot_utils.get_aperture_suffix(aperture_key),
                "ZP": zp,
                "ZPERR": zperr,
                "UL3": None,  # set_depth, once the background is finalized
                "UL5": None,
            }

            if save_plots:
                plot_zp(self, mag_key, zp_src_table, zps, zperrs, zp, zperr, mask, filt=filt)
        return phot_header

    def add_calibrated_columns(
        self, obs_src_table: Table, filt: str = None, phot_header: PhotometryHeader = None
    ) -> None:
        """
        *implicit mutation & no return

        Adds columns of calibrated magnitudes, errors, fluxes, flux errors, and SNRs to the observation source table.
        """
        keyset_filter = filt or self.image_info.filter
        phot_header = phot_header or self.phot_header
        aperture_dict = phot_header.flux_calibration.aperture_dict
        aperture_info = phot_header.flux_calibration.aperture_info

        for aperture_key in aperture_dict.keys():
            mag_key, magerr_key = phot_utils.get_mag_key(aperture_key)

            zp = aperture_info[aperture_key]["ZP"]
            zperr = aperture_info[aperture_key]["ZPERR"]

            keys = phot_utils.keyset(mag_key, keyset_filter)
            columns = phot_utils.apply_zp(obs_src_table[mag_key], obs_src_table[magerr_key], zp, zperr)

            for key, arr in zip(keys, columns):
                obs_src_table[key] = arr
                obs_src_table[key].format = ".3f"

    # def add_reference_columns(self, obs_src_table: Table, cols: Dict[str, np.ndarray]) -> None:
    #     """
    #     *implicit mutation & no return

    #     Adds reference columns to the observation source table.
    #     """
    #     for key, arr in cols.items():
    #         obs_src_table[key] = arr
    #         obs_src_table[key].format = ".3f"
    #     return

    def determine_filter(self, phot_headers: Dict[str, PhotometryHeader], save_plot=True) -> str:
        """Updates PhotometryHeader.INF_FILT with the best-matching filter inferred by the pipeline"""
        flux_calibration = self.phot_header.flux_calibration
        flux_calibration.INF_DEZP = flux_calibration.INF_FIL2 = flux_calibration.INF_DEZF = None
        alleged_filter = self.image_info.filter
        filters_checked = [k for k in phot_headers.keys()]

        self.logger.debug(f"phot_headers: {phot_headers}")
        self.logger.debug(
            "phot_headers excerpts:\n%s",
            {
                filt: {
                    "ZP_AUTO": phot_header.dict.get("ZP_AUTO", (None,))[0],
                    "EZP_AUTO": phot_header.dict.get("EZP_AUTO", (None,))[0],
                }
                for filt, phot_header in phot_headers.items()
            },
        )
        self.logger.debug(f"alleged_filter: {alleged_filter}")
        self.logger.debug(f"filters_checked: {filters_checked}")

        if len(phot_headers) == 0:
            self.logger.warning(f"No phot_headers found. Using alleged filter.", FilterCheckError)
            inferred_filter = alleged_filter
            # Persist inferred filter via PhotometryHeader (written by update_image_header())
            flux_calibration.INF_FILT = inferred_filter
            return alleged_filter

        # filter out when phot_headers[filt] is None
        dicts = {
            filt: (header.flux_calibration.zp_dict, header.flux_calibration.aperture_dict)
            for filt, header in phot_headers.items()
            if header is not None
        }
        dicts_for_plotting = dicts.copy()
        test_dicts = dicts.copy()

        self.logger.debug(f"filters_checked: {filters_checked}")
        # self.logger.debug(f"dicts: {dicts}")  # too long

        # (1) rule out filters that were not present at the time
        active_filters = self.get_active_filters()
        self.logger.debug(f"Active filters: {active_filters}")

        for filt in list(set(filters_checked) - set(active_filters)):
            if filt in test_dicts:
                test_dicts.pop(filt)
                self.logger.debug(f"Filter {filt} is not active. Removing from checklist.")

        # self.logger.debug(f"Filtered dicts: {test_dicts}")  # too long

        # (2) apply prior knowledge of zp for broad and medium band filters
        name = self.path.name
        zp_limits = {f: phot_utils.zp_max(f, name.exptime, name.gain, self.image_info.egain) for f in dicts}
        for filt, (zp_dict, _) in dicts.items():
            zp = zp_dict.get("ZP_AUTO", (None,))[0]
            if filt in test_dicts and zp is not None and zp_limits[filt] is not None and zp > zp_limits[filt]:
                test_dicts.pop(filt)
                self.logger.debug(
                    f"Filter {filt} has a zero point (zp) of {zp:.2f} beyond its zp_max {zp_limits[filt]:.2f} at this exposure. Removing from checklist."
                )
        # if (inferred_filter in BROAD_FILTERS and zp <= zp_cut) or (
        #     inferred_filter in MEDIUM_FILTERS and zp > zp_cut
        # ):
        narrowed_filters, zps, zperrs = phot_utils.dicts_to_lists(test_dicts)
        self.logger.debug(f"Narrowed filters: {narrowed_filters}")
        self.logger.debug(f"ZPs: {zps}")
        self.logger.debug(f"ZP errors: {zperrs}")
        if zperrs:
            idx = zperrs.index(min(zperrs))
            inferred_filter, zp, zperr = narrowed_filters[idx], zps[idx], zperrs[idx]
            self.logger.debug(f"Found the best-matching filter, '{inferred_filter}', with zp = {zp}+/-{zperr}.")
        elif dicts:
            zp, zperr = phot_utils.get_zp_from_dict(dicts, alleged_filter)
            self.logger.warning(
                f"Filter determination process eliminated all candidates. Inferring '{CLEAR_FILTER}' for header filter '{alleged_filter}' (zp = {zp:.2f}±{zperr:.2f})",
                FilterCheckError,
            )
            inferred_filter = CLEAR_FILTER
        else:
            self.logger.warning(
                f"No valid zero point sources found. Falling back to header filter '{alleged_filter}'",
                FilterCheckError,
            )
            flux_calibration.INF_FILT = alleged_filter
            return alleged_filter

        if save_plot:
            filters, zps, zperrs = phot_utils.dicts_to_lists(dicts_for_plotting)
            plot_filter_check(
                self,
                alleged_filter,
                inferred_filter,
                narrowed_filters,
                filters_checked,
                zps,
                zperrs,
                inactive_filters=set(filters_checked) - set(active_filters),
                zp_limits=zp_limits,
            )

        if alleged_filter != inferred_filter and inferred_filter != CLEAR_FILTER:
            orig_zp, orig_zperr = phot_utils.get_zp_from_dict(dicts, alleged_filter)
            self.logger.warning(
                f"The filter in header ({alleged_filter}; zp = {orig_zp:.2f}±{orig_zperr:.2f}) is not the best matching ({inferred_filter}; zp = {zp:.2f}±{zperr:.2f})",
                InferredFilterMismatchError,
            )
        elif alleged_filter == inferred_filter:
            self.logger.info(f"The inferred filter matches the original filter, '{alleged_filter}'")

        flux_calibration.INF_FILT = inferred_filter
        if inferred_filter == CLEAR_FILTER:  # no EZP_AUTO of its own: INF_FIL2 is the best-fitting filter, no margins
            pool = [(d[0]["EZP_AUTO"][0], f) for f, d in dicts.items() if "EZP_AUTO" in d[0]]
            flux_calibration.INF_FIL2 = min(pool)[1] if pool else None
            return inferred_filter
        flux_calibration.INF_DEZF = orig_zperr - zperr if alleged_filter != inferred_filter else 0.0
        # INF_FIL2 ranges over the whole pool (ruled-out filters included), so INF_DEZP < 0 when one of them beats INF_FILT
        others = [(d[0]["EZP_AUTO"][0], f) for f, d in dicts.items() if f != inferred_filter and "EZP_AUTO" in d[0]]
        if others:
            ezp2, flux_calibration.INF_FIL2 = min(others)
            flux_calibration.INF_DEZP = ezp2 - zperr
            if flux_calibration.INF_DEZP <= 0:
                self.logger.warning(
                    f"{flux_calibration.INF_FIL2}, ruled out of the pool, fits at least as well as {inferred_filter} "
                    f"(INF_DEZP = {flux_calibration.INF_DEZP:.3f}): the filter budget of this night may be wrong",
                    FilterInventoryError,
                )

        return inferred_filter

    def measure_color_term(self, zp_src_table: Table, phot_header: PhotometryHeader = None) -> None:
        """CTERM, ECTERM, NCTERM against Gaia BP-RP."""
        flux_calibration = (phot_header or self.phot_header).flux_calibration
        flux_calibration.CTERM = flux_calibration.ECTERM = flux_calibration.NCTERM = None
        filter_check = get_key(self.phot_conf, "filter_check")
        if filter_check is None:
            return
        filter_check = filter_check.to_dict() if hasattr(filter_check, "to_dict") else filter_check
        min_stars = filter_check.get("min_stars")
        try:
            a, a_err, n = phot_utils.color_term_of_table(zp_src_table, self.image_info.ref_mag_key, min_stars)
        except Exception as e:
            self.logger.warning(f"Color term not measured: {e!r}", FilterCheckError)
            return
        flux_calibration.NCTERM = n
        if a is None or not (np.isfinite(a) and np.isfinite(a_err)):
            self.logger.info(f"Color term undefined (NCTERM={n}, min_stars {min_stars})")
            return
        flux_calibration.CTERM, flux_calibration.ECTERM = a, a_err
        self.logger.info(
            f"Color term vs BP-RP for {self.image_info.filter}: {a:+.4f} +/- {a_err:.4f} mag/mag from {n} stars"
        )

    def filter_check_verdict(self) -> Optional[str]:
        """The failed tests of ref/qa/filter_check.yml as the rejection reason (singles only)."""
        alleged, name = self.image_info.filter, self.path.name
        filter_check = get_key(self.phot_conf, "filter_check")
        if filter_check is None:
            self._reject_reason = None
            return None
        filter_check = filter_check.to_dict() if hasattr(filter_check, "to_dict") else filter_check
        limit = phot_utils.zp_max(alleged, name.exptime, name.gain, self.image_info.egain)
        failed = phot_utils.filter_check_failures(
            self.phot_header.flux_calibration, alleged, limit, name.exptime, filter_check
        )
        reason = "; ".join(f"by key {key}={value:g}: {why}" for key, value, why in failed) or None
        self._reject_reason = reason if self._single_frame else None  # a coadd's SANITY is never re-judged
        if reason is not None:
            verdict = f"{os.path.basename(self.input_image)} {reason}"
            if self._single_frame:
                self.logger.warning(f"Rejected {verdict}", FilterMismatchError)
            else:
                self.logger.warning(f"Filter check flags {verdict}; coadds are not rejected", FilterMismatchError)
        return self._reject_reason

    def get_active_filters(self) -> set:
        """TODO: ad-hoc before DB integration"""
        from glob import glob
        from ..path import NameHandler
        from ..services.database.query import RawImageQuery

        name = NameHandler(self.input_image)
        if TRUST_ACTIVE_FILTERS_NIGHTDATE and name.nightdate and name.nightdate < TRUST_ACTIVE_FILTERS_NIGHTDATE:
            self.logger.info(
                f"Nightdate {name.nightdate} precedes {TRUST_ACTIVE_FILTERS_NIGHTDATE} (ref/deployment.yml): "
                f"the frame list is no filter inventory, so no filter is ruled out"
            )
            return ALL_FILTERS

        query = RawImageQuery()
        # Django-postresql main image db
        if query.is_connected():
            self.logger.debug(f"get_active_filters: Connected to Django-PostgreSQL raw image DB")
            all_filter_files = (
                query.on_date(name.nightdate).by_units([name.unit]).of_types(["flat", "sci"]).image_files()
            )
            if all_filter_files:
                active_filters = set(NameHandler(all_filter_files).filter)
                self.logger.debug(f"Fetched active filters from Django-PostgreSQL raw image DB: {active_filters}")
                return active_filters
            self.logger.warning(
                f"get_active_filters: empty DB result; falling back to local filesystem", FilterInventoryError
            )
        elif self.config_node.settings.is_pipeline and not self.config_node.settings.is_too:
            database_failure(
                self.logger,
                f"get_active_filters: cannot connect to Django-PostgreSQL main raw image DB",
                None,
                ConnectionError,
            )
        else:
            self.logger.warning(
                f"get_active_filters: cannot connect to Django-PostgreSQL main raw image DB", ConnectionError
            )

        # sqlite pipeline db
        # TODO
        if False:
            self.logger.debug(f"Fetched active filters from sqlite filter inventory: {active_filters}")

        self.logger.debug(f"get_active_filters: DB connection failed, fallback to local filesystem")
        # fallback to local filesystem
        try:
            template = PathHandler(
                self.input_image,
                is_pipeline=self.config_node.settings.is_pipeline,
                is_too=self.config_node.settings.is_too,
            ).conjugate
            self.logger.debug(f"Filter check glob template (PathHandler.conjugate): {template}")
            flist = glob(os.path.join(os.path.dirname(template), "*.fits"))
            flats = NameHandler(flist).pick_type(f"{NAME_TYPE_RAW}_{NAME_TYPE_FLAT}")
            scis = NameHandler(flist).pick_type(f"{NAME_TYPE_RAW}_{NAME_TYPE_SCIENCE}")
            active_filters = set(NameHandler(flats + scis).filter)
            self.logger.debug(f"Fetched active filters from local filesystem: {active_filters}")
            return active_filters
        except (SystemError, PathHandlerError) as e:
            self.logger.warning(
                f"Unable to fetch active filters from on-date inventory. Using all default filters: {e}",
                FilterInventoryError,
            )
            return ALL_FILTERS
        except Exception as e:
            self.logger.warning(
                f"Fetching active filters failed. Using all default filters: {e}", FilterInventoryError, exc_info=True
            )
            return ALL_FILTERS

    def update_image_header(
        self,
        phot_header: PhotometryHeader = None,
    ) -> None:
        """
        Update the input fits image's header with photometry information.
        """
        if phot_header is not None:
            self.logger.debug(f"Using provided phot_header at update_image_header(): {phot_header}")
        else:
            phot_header = self.phot_header
            self.logger.debug(f"Using self.phot_header at update_image_header(): {phot_header}")

        checker = Checker()
        checker.logger = self.logger
        # the running stage voids its own or a later stage's earlier rejection; a human veto stays and is not judged
        vetoed = phot_header.SANITY is False and INSPCOMM_KEY in fits.getheader(self.input_image)
        order = stage_order()
        voided = (
            phot_header.SANITY is False
            and not vetoed
            and (
                order.index(phot_header.REJ_PROC) >= order.index(self._sciproc_rejection_process_name)
                if phot_header.REJ_PROC in order
                else self._single_frame  # LEAD: no or an unknown REJ_PROC, admitted at the single's start (R1.3)
            )
        )
        if voided:
            phot_header.SANITY, phot_header.REJ_PROC = True, None
        cards = {key: card[0] for key, card in phot_header.dict.items()}
        cards["FILENAME"] = os.path.basename(self.input_image)
        if not phot_header.flux_calibration.aperture_info:
            self.logger.warning("No zero point was derived for this image.", NotEnoughSourcesError)
            phot_header.SANITY = False
            phot_header.REJ_PROC = self._sciproc_rejection_process_name
            self.logger.info(f"Setting SANITY=False for {os.path.basename(self.input_image)}")
            machine_reject(self.input_image, self._sciproc_rejection_process_name, phot_header.dict)
        elif self._reject_reason or (
            not vetoed and not checker.apply_qa_criteria(cards, dtype=self._sciproc_rejection_process_name)
        ):
            phot_header.SANITY = False
            phot_header.REJ_PROC = self._sciproc_rejection_process_name
            self.logger.info(
                f"Setting SANITY=False for {os.path.basename(self.input_image)}: {self._reject_reason or 'QA criteria'}"
            )
            machine_reject(self.input_image, self._sciproc_rejection_process_name, phot_header.dict)
        else:
            update_padded_header_smart(self.input_image, phot_header.dict)  # smart ver. for SANITY
            if voided:
                with fits.open(self.input_image, mode="update") as hdul:
                    remove_padded_header_key(hdul[0].header, REJECTION_PROCESS_HEADER_KEY)
        self.logger.info(f"Image header has been updated with photometry information (aperture, zero point, ...).")

    def write_catalog(self, obs_src_table) -> None:
        """
        Write photometry catalog to disk.

        Saves the source detection and photometry results to a catalog file.
        The catalog includes all detected sources with their measured properties
        and calculated photometric values.
        """

        phot_utils.rename_flux_radius_columns(obs_src_table)

        metadata = self.image_info.metadata
        obs_src_table.meta = metadata
        # self.obs_src_table.meta["comments"] = [
        #     "Zero point based on Gaia DR3",
        #     "Zero point uncertainty is not included in FLUX and MAG errors",
        # ]  # this interferes with table description

        # reorder gaia columns to be at the end
        if hasattr(self, "gaia_columns") and not (self._trust_header_zp):
            gaia_cols = self.gaia_columns + [
                "separation"
            ]  # e.g. ["source_id", "bp_rp", f"mag_{self.image_info.filter}"]
            present_gaia_cols = [c for c in gaia_cols if c in obs_src_table.colnames]
            missing_gaia_cols = [c for c in gaia_cols if c not in obs_src_table.colnames]
            if missing_gaia_cols:
                self.logger.warning(
                    f"Some Gaia columns are missing and being omitted: {missing_gaia_cols}.",
                    PrerequisiteNotMetError,
                )

            other_cols = [c for c in obs_src_table.colnames if c not in gaia_cols]
            obs_src_table = obs_src_table[other_cols + present_gaia_cols]

        # save
        from .. import __version__

        pipe_ver = (str(__version__), "Last Run Sciproc Pipeline Version")
        obs_src_table.meta["PIPE_VER"] = pipe_ver
        output_catalog_file = self.path.photometry.final_catalog
        tmp_catalog_file = f"{output_catalog_file}.tmp"
        try:
            write_ldac(fits.getheader(self.input_image), obs_src_table, tmp_catalog_file)
            with fits.open(tmp_catalog_file, mode="update", checksum=False) as hdul:
                hdul[0].header["PIPE_VER"] = pipe_ver
                for hdu in hdul:  # fixed comments: cfitsio stamps wall-clock time into them
                    hdu.add_datasum(when="data unit checksum")
                    hdu.add_checksum(when="HDU checksum", override_datasum=True)
            os.replace(tmp_catalog_file, output_catalog_file)
        finally:
            if os.path.exists(tmp_catalog_file):
                os.remove(tmp_catalog_file)
        self.logger.info(f"Photometry catalog is written in {os.path.basename(output_catalog_file)}")

        return


@dataclass(slots=True, frozen=True)
class ImageInfo:
    """
    Stores information extracted from a FITS image header for photometry.
    The goal is to load all required header information once and keep it frozen.
    """

    obj: str  # Object name
    filter: str  # Filter used
    unit: str  # 7DT Unit used
    dateobs: str  # Observation date/time
    egain: float  # gain in e-/ADU, not camera gain
    naxis1: int  # Image width
    naxis2: int  # Image height
    ref_mag_key: str  # Reference magnitude key
    ref_magerr_key: str  # Reference magnitude error key
    jd: float  # Julian Date
    mjd: float  # Modified Julian Date
    racent: float  # RA of image center
    decent: float  # DEC of image center
    xcent: float  # X coordinate of image center
    ycent: float  # Y coordinate of image center
    n_binning: int  # Binning factor
    pixscale: float  # Pixel scale [arcsec/pix]
    satur_level: float = 2**16 - 1  # Saturation level
    bpx_interp: bool = False  # whether bad pixels have been interpolated
    SEEINGMN: float = None
    PEEINGMN: float = None
    ELLIPMN: float = None
    ELONGMN: float = None
    SEEING: float = None
    PEEING: float = None
    ELLIP: float = None
    ELONG: float = None

    # keys needed in PhotometryHeader
    phot_header_keys: dict = None  # don't make this dict here; can be shared by multiple instances

    def __repr__(self) -> str:
        """Returns a string representation of the ImageInfo."""
        # no __dict__ with slots=True
        # return ",\n".join(f"  {k}: {v}" for k, v in self.__dict__.items() if not k.startswith("_"))
        return ",\n".join(f"  {f.name}: {getattr(self, f.name)}" for f in fields(self) if not f.name.startswith("_"))

    @property
    def metadata(self) -> Dict[str, Any]:
        """Returns a dictionary of metadata."""
        return {
            "OBJECT": self.obj,
            "FILTER": self.filter,
            "TELESCOP": self.unit,
            "DATE-OBS": self.dateobs,
            "JD": self.jd,
            "MJD": self.mjd,
        }

    @property
    def has_psf_stats_from_astrometry(self) -> bool:
        return (
            self.SEEINGMN is not None
            and self.PEEINGMN is not None
            and self.ELLIPMN is not None
            and self.ELONGMN is not None
        )

    @property
    def has_psf_stats_from_photometry(self) -> bool:
        return (self.SEEING is not None or self.PEEING is not None) and (
            self.ELLIP is not None or self.ELONG is not None
        )

    @classmethod
    def parse_image_header_info(cls, image_path: str, logger=None) -> ImageInfo:
        """Parses image information from a FITS header."""

        hdr = fits.getheader(image_path)
        wcs = WCS(image_path)

        # Center coord for reference catalog query
        xcent = (hdr["NAXIS1"] + 1) / 2.0
        ycent = (hdr["NAXIS2"] + 1) / 2.0
        racent, decent = wcs.all_pix2world(xcent, ycent, 1)
        racent = float(racent)
        decent = float(decent)

        time_obj = Time(hdr["DATE-OBS"], format="isot")
        jd = float(time_obj.jd)
        mjd = float(time_obj.mjd)

        if "INTERP" not in hdr.keys():  # if badpix uninterpolated
            interped = False
        else:
            interped = True

        if "CTYPE1" not in hdr.keys():
            # just single phot error. propagating the 3 kinds of photometry errors is not worth the effort.
            raise SinglePhotometryError.PreviousStageError(
                "Check Astrometry solution: no WCS information for Photometry"
            )

        ELLIPMN = hdr.get("ELLIPMN", None)
        ELONGMN = hdr.get("ELONGMN", None)
        if ELONGMN is None and ELLIPMN is not None:
            ELONGMN = 1 / (1 - ELLIPMN)

        ELLIP = hdr.get("ELLIP", None)
        ELONG = hdr.get("ELONG", None)
        if ELONG is None and ELLIP is not None:
            ELONG = 1 / (1 - ELLIP)

        SATURATE = hdr.get("SATURATE", None)
        if SATURATE is None:
            if logger is not None:
                logger.warning("SATURATE is not in the header. Using default value 60000.", PreviousStageError)
            else:
                print("SATURATE is not in the header. Using default value 60000.")
            SATURATE = 60000

        kwargs = dict(
            obj=hdr["OBJECT"],
            filter=hdr["FILTER"],
            unit=hdr["TELESCOP"],
            dateobs=hdr["DATE-OBS"],
            egain=float(hdr["EGAIN"]),  # effective gain for combined images
            naxis1=int(hdr["NAXIS1"]),
            naxis2=int(hdr["NAXIS2"]),
            ref_mag_key=f"mag_{hdr['FILTER']}",
            ref_magerr_key=f"magerr_{hdr['FILTER']}",
            jd=jd,
            mjd=mjd,
            racent=racent,
            decent=decent,
            xcent=xcent,
            ycent=ycent,
            n_binning=hdr["XBINNING"],
            pixscale=hdr["XBINNING"] * PIXSCALE,
            satur_level=SATURATE,
            bpx_interp=interped,
            SEEINGMN=hdr.get("SEEINGMN", None),
            PEEINGMN=hdr.get("PEEINGMN", None),
            ELLIPMN=ELLIPMN,
            ELONGMN=ELONGMN,
            SEEING=hdr.get("SEEING", None),
            PEEING=hdr.get("PEEING", None),
            ELLIP=hdr.get("ELLIP", None),
            ELONG=hdr.get("ELONG", None),
        )

        # pick up header keys needed by PhotometryHeader
        phot_header_keys: Dict[str, Any] = {}
        for key in PhotometryHeader.keys():
            if key in hdr:
                phot_header_keys[key] = hdr[key]

        for key in hdr.keys():
            if key.startswith(("AUTO", "APER", "ZP", "EZP", "UL3", "UL5", "COV_")):
                phot_header_keys[key] = hdr[key]

        kwargs["phot_header_keys"] = phot_header_keys

        return cls(**kwargs)


class HeaderBlock:
    """A block of PhotometryHeader: its annotated cards, loaded from the image header."""

    def __init__(self, header: PhotometryHeader):
        self.header = header

    @classmethod
    def keys(cls) -> Tuple[str, ...]:
        return tuple(cls.__annotations__)

    def load(self, keys: dict) -> None:
        """from ImageInfo.phot_header_keys"""
        for key in self.keys():
            if key in keys:
                setattr(self, key, keys[key])


class BasicSextractor(HeaderBlock):
    """basic_sextractor: the image as SExtractor characterizes it."""

    SEEING: float = None
    PEEING: float = None
    ELLIP: float = None
    ELONG: float = None
    SKYSIG: float = None
    SKYVAL: float = None

    @property
    def cards(self) -> Dict[str, Tuple[Any, str]]:
        return {
            "SEEING": (round(self.SEEING, 6) if self.SEEING is not None else 0, "SEEING [arcsec]"),
            "PEEING": (round(self.PEEING, 6) if self.PEEING is not None else 0, "SEEING [pixel]"),
            "ELLIP": (round(self.ELLIP, 6) if self.ELLIP is not None else 0, "ELLIPTICITY 1-B/A [0-1]"),
            "ELONG": (round(self.ELONG, 6) if self.ELONG is not None else 0, "ELONGATION A/B [1-]"),
            "SKYSIG": (round(self.SKYSIG, 6) if self.SKYSIG is not None else 0, "SKY SIGMA VALUE"),
            "SKYVAL": (round(self.SKYVAL, 6) if self.SKYVAL is not None else 0, "SKY MEDIAN VALUE"),
        }


class FluxCalibration(HeaderBlock):
    """flux_calibration: the apertures and their zero points, the filter and color-term checks, and the depth."""

    REFCAT: str = None  # "GaiaXP"
    MAGLOW: float = None
    MAGUP: float = None
    STDNUMB: int = None
    INF_FILT: str = None
    INF_DEZP: float = None
    INF_FIL2: str = None
    INF_DEZF: float = None
    CTERM: float = None
    ECTERM: float = None
    NCTERM: int = None

    def __init__(self, header: PhotometryHeader):
        super().__init__(header)
        # a dict of all information accompanying each aperture
        self.aperture_info = {}  # set here to avoid sharing between instances
        # e.g.,
        # {
        #     "APER_1": {
        #         "value": ,
        #         "COMMENT": "...",
        #         "suffix": "1",
        #         "ZP": ,
        #         "ZPERR": ,
        #         "UL3": ,
        #         "UL5":
        #     },
        #    ....
        # }
        self.cleared = False  # this run has no zero point

    def load(self, keys: dict) -> None:
        super().load(keys)
        if keys.get("ZP_AUTO") is not None:  # undefined on a rejected frame: nothing to load
            self._set_aperture_info_from_header(keys)

    @property
    def nominal_apertures(self) -> Dict:
        """Every aperture of this frame, with or without a zero point"""
        return phot_utils.get_aperture_dict(self.header.basic_sextractor.PEEING, self.header.image_info.pixscale)

    def _set_aperture_info_from_header(self, phot_header_keys: dict) -> None:
        """
        Sets aperture information from the image header.
        Relies on ImageInfo.phot_header_keys.
        """

        aperture_dict = self.nominal_apertures

        for aperture_key in aperture_dict.keys():
            mag_key, magerr_key = phot_utils.get_mag_key(aperture_key)
            suffix = phot_utils.get_aperture_suffix(aperture_key)

            zp = phot_header_keys[f"ZP_{suffix}"]
            zperr = phot_header_keys[f"EZP_{suffix}"]
            if mag_key == "MAG_AUTO":
                ul_3sig, ul_5sig = 0.0, 0.0
            else:
                ul_3sig = phot_header_keys.get(f"UL3_{suffix}")
                ul_5sig = phot_header_keys.get(f"UL5_{suffix}")

            self.aperture_info[aperture_key] = {
                "value": aperture_dict[aperture_key][0],
                "COMMENT": aperture_dict[aperture_key][1],
                "suffix": suffix,
                "ZP": zp,
                "ZPERR": zperr,
                "UL3": ul_3sig,
                "UL5": ul_5sig,
            }

    @property
    def aperture_dict(self) -> Dict:
        """same as what phot_utils.get_aperture_dict returns"""
        return {k: (v["value"], v["COMMENT"]) for k, v in self.aperture_info.items()}

    @property
    def zp_dict(self) -> Dict:
        temp = {}
        for aper, bundle in self.aperture_info.items():
            temp.update(self._zp_cards(aper, bundle))
        return temp

    @staticmethod
    def _zp_cards(aperture_key: str, bundle: dict, include_missing: bool = False) -> Dict:
        """ZP/EZP/UL3/UL5 cards of one aperture; `include_missing` emits the unset ones as undefined cards."""
        mag_key, _ = phot_utils.get_mag_key(aperture_key)
        suffix = bundle["suffix"]
        cards = {
            f"ZP_{suffix}": (bundle["ZP"], f"ZERO POINT for {mag_key}"),
            f"EZP_{suffix}": (bundle["ZPERR"], f"ZERO POINT ERROR for {mag_key}"),
        }
        if include_missing or (mag_key != "MAG_AUTO" and bundle["UL3"] is not None and bundle["UL5"] is not None):
            cards[f"UL3_{suffix}"] = (bundle["UL3"], f"3sig limitmag aper{suffix}, covariance uncorrected")
            cards[f"UL5_{suffix}"] = (bundle["UL5"], f"5sig limitmag aper{suffix}, covariance uncorrected")
        return cards

    def clear(self) -> None:
        """No zero point: forget the one loaded from the header and null every calibration card in the next write."""
        self.aperture_info = {}
        self.INF_FILT = self.INF_DEZP = self.INF_FIL2 = self.INF_DEZF = None
        self.CTERM = self.ECTERM = self.NCTERM = None
        self.cleared = True

    @property
    def null_cards(self) -> Dict:
        """Undefined cards of every zero-point product a previous run may have left: aperture diameters, ZP family."""
        cards = {}
        for aperture_key, (_, comment) in self.nominal_apertures.items():
            cards[aperture_key] = (None, comment)
            suffix = phot_utils.get_aperture_suffix(aperture_key)
            null = {"suffix": suffix, "ZP": None, "ZPERR": None, "UL3": None, "UL5": None}
            cards.update(
                self._zp_cards(aperture_key, null, include_missing=aperture_key != "AUTO")
            )  # AUTO has no UL/COV
            if suffix == "5":
                cards.update(self._corrected_cards())
        return cards

    @staticmethod
    def _corrected_cards(bundle: dict = None, cov: float = None) -> Dict:
        """UL3_5C and UL5_5C, the depth with the covariance in it: aperture 5 alone carries them, beside COV_5."""
        cards = {}
        for sigma in (3, 5):
            depth = bundle[f"UL{sigma}"] if bundle is not None and cov is not None else None
            corrected = None if depth is None else round(depth - 2.5 * np.log10(round(cov, 4)), 6)  # COV_5 as written
            cards[f"UL{sigma}_5C"] = (corrected, f"{sigma}sig limitmag aper5, corrected by COV_5")
        return cards

    @property
    def depth_apertures(self) -> Dict[str, dict]:
        """Bundles of the apertures that take a depth"""
        return {
            key: bundle
            for key, bundle in self.aperture_info.items()
            if (bundle.get("value") or 0.0) > 0 and bundle.get("ZP") is not None  # MAG_AUTO has no fixed aperture
        }

    @property
    def depth_suffixes(self) -> List[str]:
        """Suffixes n of the UL_n and COV_n cards: the depth apertures, or every fixed aperture once cleared."""
        if self.cleared:
            return [phot_utils.get_aperture_suffix(key) for key in self.nominal_apertures if key != "AUTO"]
        return [bundle["suffix"] for bundle in self.depth_apertures.values()]

    def set_depth(self) -> bool:
        """UL_n from ZP_n and the finalized background's BACKSIG, without COV_n; False when BACKSIG gives no depth."""
        noise = self.header.background.noise
        for bundle in self.depth_apertures.values():
            if noise is None:
                bundle["UL3"] = bundle["UL5"] = None
                continue
            ul_3sig, ul_5sig = phot_utils.limitmag(np.array([3, 5]), bundle["ZP"], bundle["value"], noise, 1.0)
            bundle["UL3"], bundle["UL5"] = float(ul_3sig), float(ul_5sig)
        return noise is not None

    @property
    def cards(self) -> Dict[str, Tuple[Any, str]]:
        misc_dict = {
            "REFCAT": (self.REFCAT, "REFERENCE CATALOG TYPE"),
            "MAGLOW": (self.MAGLOW, "REF MAG RANGE, LOWER LIMIT"),
            "MAGUP": (self.MAGUP, "REF MAG RANGE, UPPER LIMIT"),
            "STDNUMB": (self.STDNUMB, "# OF STD STARS TO CALIBRATE ZP"),
            "INF_FILT": (self.INF_FILT, "BEST-MATCHING FILTER INFERRED BY PIPELINE"),
            "INF_DEZP": (
                round(self.INF_DEZP, 6) if self.INF_DEZP is not None else None,
                "[mag] EZP_AUTO of INF_FIL2 - INF_FILT's",
            ),
            "INF_FIL2": (self.INF_FIL2, "Lowest-EZP_AUTO pool filter except INF_FILT"),
            "INF_DEZF": (
                round(self.INF_DEZF, 6) if self.INF_DEZF is not None else None,
                "[mag] EZP_AUTO of FILTER - INF_FILT's",
            ),
            "CTERM": (
                round(self.CTERM, 5) if self.CTERM is not None else None,
                "[mag/mag] ZP slope vs Gaia BP-RP, MAG_APER_5",
            ),
            "ECTERM": (round(self.ECTERM, 5) if self.ECTERM is not None else None, "[mag/mag] fit error of CTERM"),
            "NCTERM": (self.NCTERM, "Stars in the CTERM fit"),
        }
        # undefined INF_*/CTERM-family cards replace the values a previous run left beside INF_FILT
        inferred = ("INF_FILT", "INF_DEZP", "INF_FIL2", "INF_DEZF", "CTERM", "ECTERM", "NCTERM")
        undefined = inferred if self.INF_FILT is not None or self.cleared else ()
        cards = {k: v for k, v in misc_dict.items() if v[0] is not None or k in undefined}

        # round float values to .3f
        cards.update({k: (round(v[0], 6), v[1]) for k, v in self.aperture_dict.items()})
        cards.update({k: (round(v[0], 6), v[1]) for k, v in self.zp_dict.items() if v[0] is not None})

        background = self.header.background
        for aperture_key, bundle in self.depth_apertures.items():
            if not background.finalized:
                bundle = {**bundle, "UL3": None, "UL5": None}
            depth = self._zp_cards(aperture_key, bundle, include_missing=True)
            cards.update({k: v for k, v in depth.items() if v[0] is None and k.startswith("UL")})
            if bundle["suffix"] == "5":
                cards.update(self._corrected_cards(bundle, background.cov.get("5")))
        # no zero point: a previous run's ZP cards must not survive either, nor its STDNUMB when none was counted
        if self.cleared:
            cards.update(self.null_cards)
            if self.STDNUMB is None:
                cards["STDNUMB"] = misc_dict["STDNUMB"]
        return cards


class Background(HeaderBlock):
    """background: the off-source sky and, as a part of it, the sky-noise covariance with its COV_n."""

    BACKSIG: float = None
    BACKVAL: float = None
    BACKEST: str = None
    DEQUANT: bool = None
    BACKKSQ: float = None
    BACKFRAC: float = None
    SRCFRAC: float = None
    BACKPEAK: float = None
    BACKPKSN: float = None
    BACKOFF: float = None
    BACKSYS: float = None
    BACKSCL: int = None
    BACKN: int = None
    BACKREF: str = None
    BACKNREF: str = None

    def __init__(self, header: PhotometryHeader):
        super().__init__(header)
        self.cov = {}  # aperture suffix n -> COV_n
        self.sky = self.covariance = False  # measured in this run, or the header's kept
        self.finalized = False  # the run has decided both; no UL_n or COV_n is written before
        self.BACKPHOT = None  # not an annotated card: never loaded from the header

    def load(self, keys: dict) -> None:
        super().load(keys)
        # COV_n of the apertures the calibration loaded: a factor holds for the diameter it was measured with
        suffixes = [bundle["suffix"] for bundle in self.header.flux_calibration.aperture_info.values()]
        self.cov = {suffix: keys[f"COV_{suffix}"] for suffix in suffixes if keys.get(f"COV_{suffix}") is not None}

    @property
    def noise(self) -> Optional[float]:
        """BACKSIG when it can scale a depth"""
        usable = self.BACKSIG is not None and np.isfinite(self.BACKSIG) and self.BACKSIG > 0
        return self.BACKSIG if usable else None

    @property
    def covariance_complete(self) -> bool:
        factors = [self.cov.get(suffix) for suffix in self.header.flux_calibration.depth_suffixes]
        return all(factor is not None and np.isfinite(factor) and factor > 0 for factor in factors)

    def finalize(self, single: bool) -> None:
        """Close the run's measurement: drop the sky and the covariance it neither measured nor kept."""
        # covariance needs sky; a single has none; without a zero point there is no COV_n to keep it for
        if not self.sky or single or self.header.flux_calibration.cleared:
            self.covariance = False
        if not self.covariance:
            self.cov = {}
        if not self.sky:
            for key in self.keys():
                if single or key != "BACKEST":  # a coadd's BACKEST is ImCoadd's
                    setattr(self, key, None)
        self.finalized = True

    @property
    def cards(self) -> Dict[str, Tuple[Any, str]]:
        from ..imcoadd.background_qa import BackgroundResiduals, RESIDUAL_KEYS

        misc_dict = {
            "BACKSIG": (float(f"{self.BACKSIG:.6g}") if self.BACKSIG is not None else None, "SKY SIGMA OFF SOURCE"),
            "BACKVAL": (
                round(self.BACKVAL, 6) if self.BACKVAL is not None else None,
                "Sky level, sources masked; estimator: BACKEST",
            ),
            "BACKEST": (self.BACKEST, "10-NMAD-clipped mean (default) or MMM (crowded)"),
            "BACKPHOT": (self.BACKPHOT, "Mean correction of the catalog sky level"),
            "DEQUANT": (self.DEQUANT, "Sky mesh fitted on the dequantized copy"),
            "BACKKSQ": (self.BACKKSQ, "sum k^2 of that kernel"),
            "BACKFRAC": (self.BACKFRAC, "Fraction of pixels used for the sky estimate"),
            "SRCFRAC": (self.SRCFRAC, "Fraction of pixels covered by the source mask"),
            "BACKPEAK": (self.BACKPEAK, "[ADU] Largest mesh node excursion"),
            "BACKPKSN": (
                round(self.BACKPKSN, 2) if self.BACKPKSN is not None else None,
                "BACKPEAK / (1.4826 MAD of node excursions)",
            ),
        }
        residual = BackgroundResiduals(**{key: getattr(self, key.upper()) for key in RESIDUAL_KEYS})
        cards = residual.cards() | {k: v for k, v in misc_dict.items() if v[0] is not None}
        if self.BACKN is not None:
            cards |= residual.cards(include_missing=True)
        if self.finalized:
            cards |= {
                key: (None, comment)
                for key, (_, comment) in (residual.cards(include_missing=True) | misc_dict).items()
                if getattr(self, key) is None
            }
        flux_calibration = self.header.flux_calibration
        for suffix in flux_calibration.depth_suffixes:
            cov = self.cov.get(suffix) if self.finalized and not flux_calibration.cleared else None
            cards[f"COV_{suffix}"] = (
                round(cov, 4) if cov is not None else None,
                "Aperture noise / (BACKSIG * sqrt(pi R^2))",
            )
        return cards


class PhotometryHeader:
    """
    Builds the fits header about photometry to be written to the image.
    If the image already has the photometry result, PhotometryHeader reads it.

    This is dynamic, unlike ImageInfo. Keys like AUTHOR can be overwritten.
    """

    # must match the actual header keys
    AUTHOR: str = getpass.getuser()  # "pipeline"
    PHOTIME: str = None
    JD: float = None
    MJD: float = None
    NTRAILPX: int = None
    SANITY: Optional[bool] = None
    REJ_PROC: Optional[str] = None  # ProcessSpec.name of step that set SANITY False; FITS key REJ_PROC

    def __init__(self, image_info: ImageInfo = None):
        """If photometry result already exists, load it from the image header"""
        self.image_info = image_info
        self.basic_sextractor = BasicSextractor(self)
        self.flux_calibration = FluxCalibration(self)
        self.background = Background(self)

        if image_info is not None:
            self.PHOTIME = datetime.date.today().isoformat()

            for key in type(self).__annotations__:

                # don't skip. overridden anyway.
                # # skip these fields
                # if key in ["AUTHOR", "PHOTIME"]:
                #     continue

                if key in image_info.phot_header_keys:
                    # try:
                    setattr(self, key, image_info.phot_header_keys[key])
                    # except Exception:
                    #     pass  # silently ignore any conversion errors

            # in this order: the apertures take PEEING from basic_sextractor, the COV_n factors their apertures
            for block in (self.basic_sextractor, self.flux_calibration, self.background):
                block.load(image_info.phot_header_keys)

            if self.SANITY is not False:
                self.REJ_PROC = None  # a rejection stage recorded before a recompute must not be re-emitted

    @classmethod
    def keys(cls) -> Tuple[str, ...]:
        """Cards ImageInfo picks up from the image header: the header's own and its blocks'."""
        return tuple(cls.__annotations__) + BasicSextractor.keys() + FluxCalibration.keys() + Background.keys()

    def finalize(self, single: bool) -> bool:
        """Close the run: the background, then the depth it scales; False when BACKSIG gives no depth."""
        if not self.background.finalized:
            self.background.finalize(single)
        return self.flux_calibration.set_depth()

    @property
    def dict(self) -> Dict[str, Tuple[Any, str]]:
        """This is updated to the image header"""

        phot_header_dict = {
            "AUTHOR": (self.AUTHOR, "user who last updated photometry header"),
            "PHOTIME": (self.PHOTIME, "PHOTOMETRY TIME [KST]"),
            "JD": (self.JD, "Julian Date of the observation"),
            "MJD": (self.MJD, "Modified Julian Date of the observation"),
            "NTRAILPX": (self.NTRAILPX, "Pixels masked as satellite trail"),
            "SANITY": (self.SANITY, None),
            "REJ_PROC": (self.REJ_PROC, "Sci-process that set SANITY to False"),
        }

        # Filter out entries where the value is None
        return (
            {k: v for k, v in phot_header_dict.items() if v[0] is not None}
            | self.basic_sextractor.cards
            | self.flux_calibration.cards
            | self.background.cards
        )

    def __repr__(self) -> str:
        # return ",\n".join(f"  {k}: {v}" for k, v in self.__dict__.items() if not k.startswith("_"))
        return ",\n".join(f"  {k}: {v}" for k, v in self.dict.items())


# @dataclass
# class PhotometryCatalog:
#     """Stores the catalog-side results of photometry for a single image."""

#     image_info: ImageInfo  # link back to the image
#     obs_src_table: Table  # final catalog (with ref cols)
#     zp_src_table: Table  # subset used for ZP
#     column_data: Dict[str, np.ndarray]  # optional, if you want
