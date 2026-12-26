from __future__ import annotations  # for ImageInfo
import os
import re
import json
import time
import shutil
import numpy as np
from functools import cached_property
from typing import Any, List, Tuple, Union, Any, Optional, Literal
from dataclasses import dataclass, field
from astropy.io import fits
from astropy.coordinates import Angle
from astropy.wcs import WCS
from astropy.table import Table
from astropy.time import Time
import astropy.units as u
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack

from .. import external
from ..const.environ import REF_DIR, ASTREF_TMPFS_DIR, FRAME_THREAD_THRESHOLD, FRAME_THREADS
from ..const.observation import PIXSCALE, DEFAULT_EXPTIME, EGAIN_GAIN2750, HEADER_KEY_MAP, MAX_PADEV
from ..const.sciproc import ASTROMETRY_SPEC, REJECTION_PROCESS_HEADER_KEY, SCIPROCESS_REGISTRY
from ..errors import AstrometryError, ScampError, SolveFieldError
from ..utils import swap_ext, add_suffix, force_symlink, time_diff_in_seconds, unique_filename, atleast_1d, collapse
from ..utils.header import update_padded_header, reset_header, fitsrec_to_header
from ..utils.tile import is_ris_tile, get_ris_tiles_near
from ..services.inspection import SANITY_COMMENT, machine_reject
from ..services.memory import MemoryMonitor
from ..config import SciProcConfiguration
from ..config.utils import get_key
from ..services.setup import BaseSetup
from ..path.path import PathHandler
from ..io.cfitsldac import write_ldac
from ..services.database.handler import DatabaseHandler, database_failure
from ..services.database.image_qa import ImageQATable
from ..services.checker import Checker
from ..services.logger import Logger
from ..services.version_check import RuntimeVersionMixin
from ..photometry.utils import parse_sex_background, sextractor_zero_weight

from .utils import (
    polygon_info_header,
    read_scamp_header,
    build_wcs,
    polygon_info_header,
    get_fov_quad,
    strip_wcs,
    get_source_num_frac,
    get_num_stars,
    read_xp_colors,
)
from .evaluation import (
    evaluate_single_wcs,
    evaluate_joint_wcs,
    EvaluationResult,
    CornerStats,
    ImageStats,
    RSEPStats,
    RadialStats,
)
from .evaluation_helpers import wcs_eval_cards, bad_wcs_cards
from .generate_refcat_gaia import get_refcat_gaia, propagate_refcat


class Astrometry(BaseSetup, DatabaseHandler, Checker, RuntimeVersionMixin):
    """A class to handle astrometric solutions for astronomical images.

    This class manages the complete astrometric pipeline including plate solving,
    source extraction, and WCS header updates for astronomical images. It supports
    both sequential and parallel processing modes.

    Attributes:
        config (Configuration): Configuration object containing pipeline settings
        logger: Logger instance for recording operations and debugging
        queue (Optional[QueueManager]): Queue manager for parallel processing tasks

    Example:
        >>> astro = Astrometry(config="/data/...7DT05/m550/calib_7DT05_T00176_20250102_012738_m550_100.0.yml")
        >>> astro.run(solve_field=True, joint_scamp=True)
    """

    _process_spec = ASTROMETRY_SPEC

    def __init__(
        self,
        config: Union[str, SciProcConfiguration] = None,
        logger: Logger = None,
        queue: Union[bool, Any] = False,
        use_gpu: bool = False,
    ) -> None:
        """Initialize the astrometry module.

        Args:
            config: Configuration object or path to config file
            logger: Custom logger instance (optional)
            queue: QueueManager instance or boolean to enable parallel processing
        """
        super().__init__(config, logger, queue)
        self.logger.debug("Starting Astrometry.__init__")
        self.logger.process_error = AstrometryError
        self.logger.debug(f"Astrometry Queue is '{queue}'")

        self.start_time = time.time()

        self.qa_ids = []
        self._solvefield_offset = None
        DatabaseHandler.__init__(
            self,
            use_database=self.config_node.settings.is_pipeline,
            is_too=get_key(self.config_node.settings, "is_too", False),
        )

        if self.is_connected:
            self.process_status_id = self.create_process_data(self.config_node)
            self.reset_exceptions("astrometry")

            if self.process_status_id is not None:
                from ..services.database.handler import ExceptionHandler

                self.logger.database = ExceptionHandler(self.process_status_id)

        self._handle_input()

        if self.is_connected:
            if self.too_id is not None:
                self.logger.debug(f"Initialized DatabaseHandler for ToO data management, ToO ID: {self.too_id}")
            else:
                self.logger.debug(
                    f"Initialized DatabaseHandler for pipeline and QA data management, Pipeline ID: {self.process_status_id}"
                )
            self.update_progress(SCIPROCESS_REGISTRY.configured_progress("astrometry"), "astrometry-configured")
            if self.process_status_id is not None:
                for image_info in self.images_info:
                    qa_id = self.create_image_qa_data(image_info.image_path, self.process_status_id)
                    self.qa_ids.append(qa_id)
                    self.create_image_qa_dependencies(image_info.image_path, qa_id)

        self.logger.debug("Finished Astrometry.__init__")

    @classmethod
    def from_list(cls, images: List[str], working_dir: str = None):
        images = [os.path.abspath(image) for image in sorted(atleast_1d(images))]  # this is critical for soft links
        for image in images:
            if not os.path.exists(image):
                raise FileNotFoundError(f"File does not exist: {image}")

        config = SciProcConfiguration.user_config(input_images=images, working_dir=working_dir, logger=True)
        return cls(config=config)

    @property
    def sequential_task(self):
        """[(number, name, use_gpu), ...]"""
        return [(1, "run", False)]

    def clear_cache(self) -> None:
        """Clear the cache directory, factory/astrometry or tmp/astrometry"""
        import shutil

        self.logger.info(f"Clearing Astrometry factory")
        astrometry_factory = self.path.astrometry.factory.dir  # this generates factory if not exists
        self.logger.debug(f"Deleting {astrometry_factory}")
        shutil.rmtree(astrometry_factory)
        # PathHandler's mkdir cache prevents regeneration; regenerate manually
        os.makedirs(astrometry_factory, exist_ok=True)
        self.logger.debug(f"Re-generated {astrometry_factory}")

    def _handle_input(self):
        self.logger.info("Defining paths for astrometry")
        self.logger.debug("Starting Astrometry._handle_input")
        # self.path_astrometry = self.path.astrometry.factory.dir

        # prefer astrometry.input_images if set
        local_input_images = get_key(self.config_node, "astrometry.input_images")
        if local_input_images is not None:
            input_images = local_input_images
        # otherwise use the common input
        else:
            input_images = self.config_node.input.calibrated_images
            self.config_node.astrometry.input_images = input_images

        input_images = [image for image in atleast_1d(input_images) if image]
        if not input_images:
            self.logger.error("No input images found for astrometry.", AstrometryError.EmptyInput)
            raise AstrometryError.EmptyInputError("No input images found for astrometry.")

        missing_images = [image for image in input_images if not os.path.exists(image)]
        if missing_images:
            missing_preview = ", ".join(missing_images[:3])
            suffix = "..." if len(missing_images) > 3 else ""
            self.logger.error(
                f"Missing input image(s) for astrometry: {missing_preview}{suffix}",
                AstrometryError.FileNotFound,
            )
            raise AstrometryError.FileNotFoundError(f"Input image does not exist: {missing_images[0]}")

        ahead_file = self.config_node.astrometry.ahead_file
        if ahead_file and not os.path.exists(ahead_file):  # SCAMP ignores a missing AHEAD file silently
            self.logger.error(f"astrometry.ahead_file does not exist: {ahead_file}", AstrometryError.FileNotFound)
            raise AstrometryError.FileNotFoundError(f"astrometry.ahead_file does not exist: {ahead_file}")

        self.input_images = input_images
        # self.apply_sanity_filter_and_report()  # astrometry is the starter: nothing to filter out
        self.config_node.astrometry.input_images = self.input_images
        if not self.input_images:
            self.logger.error("No input images remain after SANITY filter.", AstrometryError.EmptyInput)
            raise AstrometryError.EmptyInputError("No input images remain after SANITY filter.")

        # Drop human vetoes and preprocess rejections. Filter after the config is set, so it keeps the full input list.
        self.apply_sanity_filter_and_report(current_process=ASTROMETRY_SPEC)
        if not self.input_images:
            self.logger.error(
                "All input images are rejected: human-rejected or failing the preprocess QA.",
                AstrometryError.EmptyInputAfterSanityRejection,
            )
            raise AstrometryError.EmptyInputAfterSanityRejectionError(
                "All input images are rejected: human-rejected or failing the preprocess QA."
            )

        # set ImageInfo
        n = len(self.input_images)  # frame k of N tags every per-frame line; a lone image needs no tag
        self.images_info = [
            ImageInfo.from_fits(
                image, self.path, self.logger.tagged(f"[{i+1}/{n}]") if n > 1 else self.logger, id=f"[{i+1}/{n}]"
            )
            for i, image in enumerate(self.input_images)
        ]

        # generate local astrefcat if not exists
        local_astref = self.config_node.astrometry.local_astref or self.path.astrometry.astrefcat
        if local_astref and not os.path.exists(local_astref):
            # Try to generate the reference catalog automatically
            try:
                self.logger.info(f"Local astrefcat {local_astref} does not exist. Generating from image header...")
                # Extract necessary info from first image
                self.ensure_astrefcat(local_astref, self.images_info[0].image_path, self.path, self.logger)
                self.logger.info(f"Generated reference catalog: {local_astref}")
            except Exception as e:
                self.logger.error(
                    f"Failed to generate reference catalog: {e}. Proceeding without local astrefcat.",
                    AstrometryError.AstrometryReferenceGenerationError,
                    exc_info=True,
                )

                local_astref = None
        self.config_node.astrometry.local_astref = local_astref

        self.astref_imhead, self.astref_table, self._joint_astref_epoch = None, None, None
        if local_astref and os.path.exists(local_astref):
            self.astref_imhead = fitsrec_to_header(fits.getdata(local_astref, ext=1))
            self.astref_table = Table.read(local_astref, hdu=2)
        self.logger.debug("Finished Astrometry._handle_input")

    def epoch_astrefcat(self, image_info: ImageInfo) -> Optional[str]:
        """refcat propagated to the frame epoch for SCAMP"""
        if self.astref_table is None:
            return self.config_node.astrometry.local_astref
        if image_info.epoch_astrefcat is None or not os.path.exists(image_info.epoch_astrefcat):
            path = collapse(image_info.path.astrometry.factory.epoch_astrefcat, raise_error=True)
            table = propagate_refcat(self.astref_table, image_info.epoch)
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                write_ldac(self.astref_imhead, table, path)
            except OSError as e:
                image_info.astref_table, image_info.epoch_astrefcat = None, None
                image_info.logger.warning(f"cannot write propagated refcat {path} ({e}); using the tile")
                return self.config_node.astrometry.local_astref
            image_info.astref_table, image_info.epoch_astrefcat = table, path
            image_info.logger.debug(f"refcat propagated to {image_info.epoch:.3f}: {path}")
        return image_info.epoch_astrefcat

    def joint_epoch_astrefcat(self, images_info: List[ImageInfo]) -> Optional[str]:
        """refcat propagated to the median frame epoch for joint SCAMP"""
        if self.astref_table is None:
            return self.config_node.astrometry.local_astref
        epoch = float(np.median([ii.epoch for ii in images_info]))
        path = self.path.astrometry.factory.joint_epoch_astrefcat
        if self._joint_astref_epoch != epoch or not os.path.exists(path):
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                write_ldac(self.astref_imhead, propagate_refcat(self.astref_table, epoch), path)
            except OSError as e:
                self._joint_astref_epoch = None
                self.logger.warning(f"Cannot write joint propagated refcat {path} ({e}); using the tile")
                return self.config_node.astrometry.local_astref
            self._joint_astref_epoch = epoch
            self.logger.debug(f"Joint refcat propagated to {epoch:.3f}: {path}")
        return path

    @staticmethod
    def _sweep_stale_astref_dirs() -> None:
        """remove tmpfs refcat dirs of dead processes"""
        if not os.path.isdir(ASTREF_TMPFS_DIR):
            return
        for name in os.listdir(ASTREF_TMPFS_DIR):
            if name.isdigit() and not os.path.exists(f"/proc/{name}"):
                shutil.rmtree(os.path.join(ASTREF_TMPFS_DIR, name), ignore_errors=True)

    def _cleanup_epoch_astrefcats(self) -> None:
        """remove this process's tmpfs refcats"""
        pid_dir = self.path.astrometry.factory.astref_tmpfs_dir()
        if pid_dir and os.path.isdir(pid_dir):
            shutil.rmtree(pid_dir, ignore_errors=True)
            self.logger.debug(f"Removed {pid_dir}")

    def run(
        self,
        se_preset: str = "prep",
        joint_scamp: bool = False,
        evaluate_prep_sol: bool = True,
        max_scamp_iter: int = 1,
        use_threading_for_eval: bool = False,
        # use_gpu: bool = False,
        overwrite=False,
        sex_args=[],
        solvefield_args=[],
        debug_plot: bool = False,
        solve_field_policy: Literal["default", "force", "avoid"] = "default",
    ) -> None:
        """Execute the complete astrometry pipeline.

        Performs a sequence of operations including plate solving, source extraction,
        and WCS header updates. Supports both parallel and sequential processing.

        Args:
            solve_field: Whether to run plate-solving
            joint_scamp: Whether to run SCAMP jointly on all images
            use_missfits: Whether to use missfits for header updates
            processes: List of operations to perform
            prefix: Prefix for sextractor
        """
        try:
            self.start_time = time.time()

            self.logger.info(f"Start 'Astrometry'")
            self.logger.debug(f"Starting Astrometry.run")

            overwrite = self.resolve_overwrite(overwrite)
            self._sweep_stale_astref_dirs()

            avoid_solvefield = False
            force_solve_field = False
            if solve_field_policy == "avoid":
                avoid_solvefield = True
            elif solve_field_policy == "force":
                force_solve_field = True
            elif not solve_field_policy == "default":
                raise Astrometry.ValueError(f"Invalid solve_field_policy: {solve_field_policy}")

            if overwrite:
                self.clear_cache()

            self.inject_wcs_guess()

            # run Source Extractor to understand the images
            self.run_sextractor(sex_preset=se_preset, sex_options=sex_args, overwrite=overwrite)

            # early QA to exclude severely faulty images
            self.perform_early_qa()

            # flexibly iterate to refine
            for i, image_info in enumerate(self.images_info):
                if not image_info.sane:
                    image_info.logger.info("SANITY F. Skipping astrometry run")
                    continue

                try:
                    if force_solve_field:
                        # raise AstrometryError.NotImplementedError("force_solve_field")
                        self._solve_field_suite(
                            i,
                            image_info,
                            overwrite=overwrite,
                            solvefield_args=solvefield_args,
                            use_threading_for_eval=use_threading_for_eval,
                            max_scamp_iter=max_scamp_iter,
                            evaluate_prep_sol=evaluate_prep_sol,
                            debug_plot=debug_plot,
                        )
                        self._finalize_astrometry_sanity(image_info)
                        continue

                    # run initial solve: scamp or solve-field
                    try:
                        scamp_success = self._scamp_suite(
                            i,
                            image_info,
                            overwrite=overwrite,
                            use_threading_for_eval=use_threading_for_eval,
                            max_scamp_iter=max_scamp_iter,
                            joint_scamp=joint_scamp,
                            avoid_solvefield=avoid_solvefield,
                            evaluate_prep_sol=evaluate_prep_sol,
                            debug_plot=debug_plot,
                        )
                    except AstrometryError.SolutionEvaluationFailedError:
                        if avoid_solvefield:
                            raise
                        scamp_success = False

                    if not scamp_success or (image_info.bad and not avoid_solvefield):
                        self._solve_field_suite(
                            i,
                            image_info,
                            overwrite=overwrite,
                            solvefield_args=solvefield_args,
                            use_threading_for_eval=use_threading_for_eval,
                            max_scamp_iter=max_scamp_iter,
                            evaluate_prep_sol=evaluate_prep_sol,
                            debug_plot=debug_plot,
                        )

                    self._finalize_astrometry_sanity(image_info)
                except (AstrometryError.ImageQualitySuspectedError, AstrometryError.SolutionEvaluationFailedError) as e:
                    if avoid_solvefield and isinstance(e, AstrometryError.SolutionEvaluationFailedError):
                        raise
                    image_info.logger.warning(str(e), AstrometryError.exception(e))
                    image_info.SANITY = False
                    self._write_astrometry_sanity_rejection_to_header(
                        image_info.image_path, fits.Header(image_info.cards)
                    )

            if not any(image_info.sane for image_info in self.images_info):
                self.logger.error(
                    "All images rejected: image quality suspected.", AstrometryError.EmptyInputAfterSanityRejection
                )
                self._mirror_rejections()
                raise AstrometryError.EmptyInputAfterSanityRejectionError(
                    "All images rejected: image quality suspected."
                )

            # evaluate main scamp result
            self.evaluate_solution(use_threading=use_threading_for_eval, scamp_preset="main", overwrite=overwrite)
            self.update_progress(
                SCIPROCESS_REGISTRY.milestone_progress("astrometry", "scamp_main_eval"), "astrometry-scamp-main-eval"
            )
            # update the input image
            self.update_header()
            self.update_progress(SCIPROCESS_REGISTRY.completed_progress("astrometry"), "astrometry")

            if self.is_connected:
                for image_info, qa_id in zip(self.images_info, self.qa_ids):
                    qa_data = ImageQATable.from_file(image_info.image_path, process_status_id=self.process_status_id)
                    # update_data expects (target_id, **kwargs)
                    self.image_qa.update_data(qa_id, **qa_data.to_dict())
                self.sync_config_dependencies()

            self.config_node.flag.astrometry = True
            self.record_runtime_version()

            self.logger.info(
                f"'Astrometry' is completed in {time_diff_in_seconds(self.start_time)} seconds "
                f"({time_diff_in_seconds(self.start_time, return_float=True) / len(self.images_info):.2f} seconds per image)"
            )
            self.logger.debug(MemoryMonitor.log_memory_usage)
        except Exception as e:
            self.logger.error(
                f"Error during astrometry processing: {str(e)}",
                AstrometryError.exception(e),  # UnknownError if unregistered error
                exc_info=True,
            )
            raise
        finally:
            self._cleanup_epoch_astrefcats()

    def perform_early_qa(self):
        """
        Updates ImageInfo.SANITY and ImageInfo.early_qa_cards.
        Subsequent processes exclude image_info.SANITY==False input images.
        """
        idx_to_exclude = []
        xp_colors = {}
        for i, image_info in enumerate(self.images_info):
            if image_info.filter not in xp_colors:
                xp_colors[image_info.filter] = self._load_xp_colors(image_info)
            image_info.set_early_qa_stats(
                sci_cat=image_info.prep_cat,
                ref_cat=self.config_node.astrometry.local_astref,
                skysig=image_info.skysig,
                exptime=image_info.exptime,
                xp_colors=xp_colors[image_info.filter],
            )
            flag = self.apply_qa_criteria(header=fits.Header(image_info.early_qa_cards), dtype=ASTROMETRY_SPEC.name)
            image_info.SANITY = flag  # true if nothing to check
            if not image_info.sane:
                idx_to_exclude.append(i)
                image_info.logger.info(
                    f"Early QA rejected {os.path.basename(image_info.image_path)}! "
                    f"Skipping all subsequent processing, including Astrometry and Photometry."
                )
                self.logger.warning(
                    f"Early QA rejected {os.path.basename(image_info.image_path)}! Skipping all subsequent processing, including Astrometry and Photometry.",
                    AstrometryError.EarlyQARejection,
                )
                machine_reject(image_info.image_path, ASTROMETRY_SPEC.name, fits.Header(image_info.early_qa_cards))
                continue

        # we check ii.sane. no need to pop
        # if idx_to_exclude:
        #     for i in idx_to_exclude:
        #         excluded_image = self.input_images.pop(i)
        #         self.logger.debug(f"Excluded image {os.path.basename(excluded_image)} in early QA")
        #     self.config_node.astrometry.input_images = self.input_images
        #     # rerun to redefine shrunk paths
        #     self.define_paths()

        # reject if all images are rejected by early QA
        if not any(image_info.SANITY for image_info in self.images_info):
            self.logger.error("All images rejected by early QA.", AstrometryError.EarlyQARejectionError)
            self.update_progress(
                SCIPROCESS_REGISTRY.milestone_progress("astrometry", "all_rejected_early_qa"),
                "rejected-all-by-early-qa",
            )
            self._mirror_rejections()
            raise AstrometryError.EarlyQARejectionError("All images rejected by early QA.")

    def _load_xp_colors(self, image_info: ImageInfo) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Gaia G and XP mag_<filter> of the photometric ref: the tile CSV, else the RIS tiles around the frame"""
        obj = collapse(image_info.path.name.obj)
        tile_cat = image_info.path.photometry.get_ref_cat(obj)
        if is_ris_tile(obj) and os.path.exists(tile_cat):
            ref_cats = [tile_cat]
        else:
            tiles = get_ris_tiles_near(image_info.racent, image_info.decent, radius=1.2)  # as aggregate_tile_refcats
            ref_cats = [f for f in map(image_info.path.photometry.get_ref_cat, tiles) if os.path.exists(f)]
        xp_colors = read_xp_colors(ref_cats, image_info.filter)
        if xp_colors is None:
            self.logger.warning(
                f"No Gaia XP mag_{image_info.filter} reference for early QA of {obj}. Counting Gaia G as before.",
                AstrometryError.PrerequisiteNotMet,
            )
        return xp_colors

    def _finalize_astrometry_sanity(self, image_info: ImageInfo) -> None:
        """Mark image insane if no valid main-scamp WCS solution was obtained after scamp/solve-field attempts"""
        failed = "no valid WCS solution" if image_info.invalid else "bad WCS solution" if image_info.bad else None
        if not failed and (image_info.fit_sep_stats is None or image_info.fit_sep_stats.Q2 is None):
            failed = "WCS solution without a fit statistic"
            image_info.logger.warning(
                f"No fit statistic for {os.path.basename(image_info.image_path)}: image quality suspected",
                AstrometryError.ImageQualitySuspected,
            )
        if failed:
            image_info.logger.info(f"SANITY F: {failed} after scamp/solve-field")
            image_info.SANITY = False
            try:
                self._write_astrometry_sanity_rejection_to_header(image_info.image_path, fits.Header(image_info.cards))
            except Exception as hdr_exc:
                self.logger.error(
                    f"Failed to write SANITY/REJ_PROC for {os.path.basename(image_info.image_path)}: {hdr_exc}"
                )
                raise hdr_exc

    def _write_astrometry_sanity_rejection_to_header(self, image_path: str, cards: fits.Header = None) -> None:
        """Write SANITY=F and REJ_PROC so downstream (e.g. single photometry) can match on re-run."""
        machine_reject(image_path, ASTROMETRY_SPEC.name, cards)

    def _mirror_rejections(self) -> None:
        """Refresh the inputs' image_qa rows from their headers before an all-rejected raise."""
        if not self.is_connected:
            return
        try:
            for image_info, qa_id in zip(self.images_info, self.qa_ids):
                qa_data = ImageQATable.from_file(image_info.image_path, process_status_id=self.process_status_id)
                self.image_qa.update_data(qa_id, **qa_data.to_dict())
        except Exception as e:
            database_failure(self.logger, f"Failed to mirror the rejections into image_qa: {e}", e)

    def _solve_field_suite(
        self,
        i: int,
        image_info: ImageInfo,
        overwrite: bool = True,
        solvefield_args: str = None,
        use_threading_for_eval: bool = False,
        max_scamp_iter: int = 3,
        evaluate_prep_sol: bool = False,
        debug_plot: bool = False,
    ):
        image_info.logger.warning(
            f"Solve-field triggered, better solution not guaranteed for {image_info.prep_cat}",
            AstrometryError.AlternativeSolver,
        )

        # last resort for this image alone: failures are reported by the callees and leave no valid solved head,
        # so _finalize_astrometry_sanity marks the image SANITY F instead of the run aborting here.
        if os.path.exists(image_info.solved_head):
            os.remove(image_info.solved_head)  # the failed or bad SCAMP head must not stand in for a solution
        searches = [[], ["--radius", "180"]]
        if self._solvefield_offset:
            dra, ddec = self._solvefield_offset
            searches.insert(
                0, ["--ra", f"{(image_info.racent + dra) % 360:.4f}", "--dec", f"{image_info.decent + ddec:.4f}"]
            )
        for search in searches:
            if self.run_solve_field(
                input_catalogs=image_info.prep_cat,
                solvefield_args=[*solvefield_args, "--overwrite", *search],
                raise_error=False,
            ):
                break
        else:
            return

        if search:  # solved away from the header position: the reference catalog is cut around the solved center
            try:
                ra, dec = (fits.getval(image_info.sip_wcs, key) for key in ("CRVAL1", "CRVAL2"))
                self._solvefield_offset = (ra - image_info.racent, dec - image_info.decent)
                refcat = collapse(image_info.path.astrometry.factory.epoch_astrefcat, raise_error=True)
                if os.path.exists(refcat):
                    os.remove(refcat)
                get_refcat_gaia(refcat, ra, dec, image_info.naxis1, image_info.naxis2, image_info.pixscale)
                image_info.astref_table = propagate_refcat(Table.read(refcat, hdu=2), image_info.epoch)
                write_ldac(fitsrec_to_header(fits.getdata(refcat, ext=1)), image_info.astref_table, refcat)
                image_info.epoch_astrefcat = refcat
            except Exception as e:
                image_info.logger.warning(
                    f"Cannot cut the refcat around the solved center of {image_info.prep_cat}: {e}",
                    AstrometryError.AstrometryReferenceGenerationError,
                )
                return

        if evaluate_prep_sol:
            self.evaluate_solution(
                images_info=image_info,
                suffix="solvefieldwcs",
                plot=debug_plot,
                use_threading=use_threading_for_eval,
                export_eval_cards=True,
                overwrite=overwrite,
            )

        image_info.logger.info(f"Running main scamp iteration for {image_info.prep_cat}")
        self._iterate_scamp(
            image_info,
            evaluate_prep_sol,
            use_threading_for_eval,
            max_scamp_iter,
            overwrite=True,
            plot=debug_plot,
            raise_error=False,
        )

    def _scamp_suite(
        self,
        i: int,
        image_info: ImageInfo,
        overwrite: bool = True,
        use_threading_for_eval: bool = False,
        max_scamp_iter: int = 3,
        joint_scamp: bool = False,
        avoid_solvefield: bool = False,
        evaluate_prep_sol: bool = False,
        debug_plot: bool = False,
    ) -> bool:
        """
        Full flow of a scamp-only astrometry run with solution evalution.
        Wraps around run_scamp & _iterate_scamp.
        Returns False if scamp fails for whatever reason
        """

        # initial solve with prep scamp
        prep_scamp_success = self.run_scamp(
            image_info,
            scamp_preset="prep",
            joint=joint_scamp,
            overwrite=overwrite,
            raise_error=False,
        )
        self.update_progress(
            SCIPROCESS_REGISTRY.milestone_progress("astrometry", "scamp_prep"), "astrometry-scamp-prep"
        )
        if not prep_scamp_success and not avoid_solvefield:
            return False

        if evaluate_prep_sol:
            self.evaluate_solution(
                images_info=image_info,
                suffix="prepwcs",
                use_threading=use_threading_for_eval,
                export_eval_cards=True,
                overwrite=overwrite,
                plot=debug_plot,
            )

        image_info.logger.info(f"Running main scamp iteration for {image_info.prep_cat}")

        # main scamp with iterations
        main_scamp_success = self._iterate_scamp(
            image_info,
            evaluate_prep_sol,
            use_threading_for_eval,
            max_scamp_iter,
            overwrite=overwrite,
            raise_error=avoid_solvefield,  # suppress raise to move on to solve-field
        )

        self.update_progress(
            SCIPROCESS_REGISTRY.milestone_progress("astrometry", "scamp_main"), "astrometry-scamp-main"
        )
        image_info.logger.info(f"Scamp iteration completed for {image_info.prep_cat}")

        if image_info.bad:
            image_info.logger.warning(
                f"Bad solution. UNMATCH: "
                f"{image_info.rsep_stats.unmatched_fraction if image_info.rsep_stats.unmatched_fraction is not None else 'None'}, "
                # f"RSEP_P95: {image_info.rsep_stats.separation_stats.P95 if image_info.rsep_stats.separation_stats.P95 is not None else 'None'} "
                f"RSEP_Q2: {image_info.rsep_stats.separation_stats.Q2 if image_info.rsep_stats.separation_stats.Q2 is not None else 'None'} "
                f"WSEP_Q2: {image_info.fit_sep_stats.Q2 if image_info.fit_sep_stats.Q2 is not None else 'None'} "
                f"after {max_scamp_iter} iterations for {image_info.image_path}",
                AstrometryError.BadWcsSolution,
            )
        else:
            image_info.logger.info(
                f"SCAMP stats - "
                f"UNMATCH: {image_info.rsep_stats.unmatched_fraction if image_info.rsep_stats.unmatched_fraction is not None else 'None'}, "
                f"SEP_P95: {image_info.rsep_stats.separation_stats.P95 if image_info.rsep_stats.separation_stats.P95 is not None else 'None'}, "
                f"SEP_Q2: {image_info.rsep_stats.separation_stats.Q2 if image_info.rsep_stats.separation_stats.Q2 is not None else 'None'}, "
                f"WSEP_P95: {image_info.fit_sep_stats.P95 if image_info.fit_sep_stats.P95 is not None else 'None'}"
            )

        return main_scamp_success or avoid_solvefield

    def _iterate_scamp(
        self,
        image_info: ImageInfo,
        evaluate_prep_sol,
        use_threading,
        max_scamp,
        overwrite=True,
        plot=False,
        joint=False,
        raise_error=True,
    ):
        """
        Wrapper of run_scamp for a `single` image.
        Handles scamp iteration & evaluation for main astrometry
        """

        if not overwrite:
            # if not image_info.invalid:
            image_info.logger.debug(
                f"ImageInfo solved_head: {image_info.solved_head}, " f"rsep_stats: {type(image_info.rsep_stats)}"
            )

        for _ in range(max_scamp):
            last_scamp_success = self.run_scamp(
                image_info,
                scamp_preset="main",
                joint=joint,
                # overwrite=(_ == max_scamp - 1 or overwrite),
                overwrite=True,
                raise_error=raise_error,
            )
            if evaluate_prep_sol:
                self.evaluate_solution(
                    images_info=image_info,
                    suffix="iterwcs",
                    plot=plot,
                    isep=False,
                    use_threading=use_threading,
                    export_eval_cards=True,
                    overwrite=overwrite,
                )
                if image_info.rsep_stats is None:
                    raise AstrometryError.ImageQualitySuspectedError(
                        f"Solution evaluation returned no metrics for "
                        f"{os.path.basename(image_info.image_path)}: blank or trailed frame suspected. "
                        "Human inspection advised; record the verdict with services.inspection.inspect_images (INSPCOMM)."
                    )
                image_info.logger.debug(
                    f"UNMATCH: "
                    f"{image_info.rsep_stats.unmatched_fraction if image_info.rsep_stats.unmatched_fraction is not None else 'None'}\n"
                    f"SEP_P95: "
                    f"{image_info.rsep_stats.separation_stats.P95 if image_info.rsep_stats.separation_stats.P95 is not None else 'None'}\n"
                    f"SEP_Q2: "
                    f"{image_info.rsep_stats.separation_stats.Q2 if image_info.rsep_stats.separation_stats.Q2 is not None else 'None'}"
                )
                if image_info.good:
                    self.logger.debug(f"Stop iterating at {_}")
                    break

        return last_scamp_success

    # deprecated
    def _run_joint(
        self,
        se_preset: str = "prep",
        joint_scamp: bool = True,
        force_solve_field: bool = False,
        evaluate_prep_sol: bool = True,
        refine_init_wcs: bool = True,
        use_threading: bool = False,
        # processes=["sextractor", "scamp", "header_update"],
        # use_gpu: bool = False,
    ) -> None:
        """Execute the complete astrometry pipeline.

        Performs a sequence of operations including plate solving, source extraction,
        and WCS header updates. Supports both parallel and sequential processing.

        Args:
            solve_field: Whether to run plate-solving
            joint_scamp: Whether to run SCAMP jointly on all images
            use_missfits: Whether to use missfits for header updates
            processes: List of operations to perform
            prefix: Prefix for sextractor
        """
        try:
            start_time = self.start_time or time.time()

            self.logger.info(f"Start 'Astrometry'")

            self._handle_input()

            self.inject_wcs_guess()
            # Source Extractor
            self.run_sextractor(sex_preset=se_preset)

            # run initial solve: scamp or solve-field
            try:
                if force_solve_field:
                    raise Exception("Force solve field")
                self.run_scamp(scamp_preset="prep", joint=False)
                if evaluate_prep_sol:
                    self.evaluate_solution(suffix="prepwcs", use_threading=use_threading, export_eval_cards=True)
            except Exception as e:
                if evaluate_prep_sol:
                    self.evaluate_solution(suffix="prepwcs", use_threading=use_threading, export_eval_cards=True)
                self.logger.warning(e, AstrometryError.UnknownError)

                self.run_solve_field()
                if evaluate_prep_sol:
                    self.evaluate_solution(suffix="solvefieldwcs", use_threading=use_threading, export_eval_cards=True)

            # even more refinement
            if refine_init_wcs:
                self.run_scamp(scamp_preset="main", joint=False)
                if evaluate_prep_sol:
                    self.evaluate_solution(suffix="prep2wcs", use_threading=use_threading, export_eval_cards=True)

            # run main scamp
            self.run_scamp(scamp_preset="main", joint=joint_scamp)
            self.evaluate_solution(use_threading=use_threading)

            # update the input image
            self.update_header()

            self.config_node.flag.astrometry = True
            self.record_runtime_version()

            self.logger.info(
                f"'Astrometry' is completed in {time_diff_in_seconds(start_time)} seconds "
                f"({time_diff_in_seconds(start_time, return_float=True) / len(self.images_info):.2f} seconds per image)"
            )
            self.logger.debug(MemoryMonitor.log_memory_usage)
        except Exception as e:
            self.logger.error(
                f"Error during astrometry processing: {str(e)}", AstrometryError.UnknownError, exc_info=True
            )
            raise

    def inject_wcs_guess(
        self,
        input_images: List[str] = None,
        wcs_list: List[WCS | fits.Header] = None,
        reset_image_header: bool = True,
    ) -> None:
        """Inject WCS into image header."""

        input_images = input_images or [ii.image_path for ii in self.images_info]
        self.logger.info(f"Injecting initial WCS into {len(input_images)} image(s)")

        if wcs_list:
            self.logger.debug("WCS to inject provided.")
            assert len(wcs_list) == len(input_images)
        else:
            self.logger.debug("No WCS provided. Using coarse WCS from image header.")
            wcs_list = [image_info.coarse_wcs for image_info in self.images_info]
        assert len(input_images) == len(wcs_list)

        def _update_header(image, wcs, reset_image_header):
            self.logger.debug(f"Injecting WCS into {image}")

            if reset_image_header:
                self.reset_headers(image)

            if isinstance(wcs, fits.Header):
                wcs_header = wcs
            elif isinstance(wcs, WCS):
                wcs_header = wcs.to_header(relax=True)
            else:
                raise ValueError(f"Invalid WCS type: {type(wcs)}")

            with fits.open(image, mode="update") as hdul:
                hdul[0].header.update(wcs_header)

        for image, wcs in zip(input_images, wcs_list):
            _update_header(image, wcs, reset_image_header)

    def reset_headers(self, input_images: str | List[str] = None) -> None:
        """Reset header of input images."""
        input_images = atleast_1d(input_images or [ii.image_path for ii in self.images_info])
        for image in input_images:
            self.logger.debug(f"Resetting header of {image}")
            reset_header(image)

    def run_sextractor(
        self,
        input_images: List[str] = None,
        output_catalogs: List[str] = None,
        sex_preset: str = "prep",
        sex_options: dict = None,
        overwrite=False,
    ) -> List[str]:
        """Run Source Extractor on solved images.

        Extracts sources from solved images for use in SCAMP calibration.
        Creates FITS_LDAC format catalogs required by SCAMP.

        Args:
            files: Paths to astrometrically solved FITS files

        Returns:
            List of paths to generated source catalogs
        """
        # parallelize if queue=True
        self.logger.info("Start pre-sextractor")
        self.logger.debug(MemoryMonitor.log_memory_usage)
        images_info = [ii for ii in self.images_info if ii.sane] if input_images is None else None
        satellite_options = self.config_node.astrometry.satellite_mask
        input_images = input_images or [ii.soft_link_to_input_image for ii in self.images_info if ii.sane]
        output_catalogs = output_catalogs or [ii.prep_cat for ii in self.images_info if ii.sane]

        def _extract(i, solved_image, prep_cat):
            """Trail search and SExtractor of one frame; no DB, config or progress writes."""
            with ExitStack() as stack:
                options = dict(sex_options or {})
                # a reused catalog takes no weight map: no trail search, NTRAILPX stays absent (not evaluated)
                if satellite_options["enabled"] and not external.sextractor_output_reusable(
                    prep_cat, overwrite=overwrite
                ):
                    ntrailpx, weight_options = stack.enter_context(
                        sextractor_zero_weight(solved_image, satellite_options, logger=self.logger)
                    )
                    options.update(weight_options)
                    if images_info is not None:
                        images_info[i].ntrailpx = ntrailpx
                _, sexout = external.sextractor(
                    solved_image,
                    outcat=prep_cat,
                    sex_preset=sex_preset,
                    logger=self.logger,
                    sex_options=options,
                    fits_ldac=True,
                    overwrite=overwrite,
                    return_sex_output=True,
                )
            return sexout

        # if self.queue:
        #     self._submit_task(
        #         external.sextractor,
        #         input_images,
        #         outcat=output_catalogs,
        #         prefix=se_preset,
        #         sex_args=sex_args,
        #         logger=self.logger,
        #         fits_ldac=True,
        #         overwrite=overwrite,
        #     )
        # else:
        # Run sextractor sequentially
        jobs = list(zip(input_images, output_catalogs))
        pool = ThreadPoolExecutor(max_workers=FRAME_THREADS) if len(jobs) > FRAME_THREAD_THRESHOLD else None
        futures = [pool.submit(_extract, i, *job) for i, job in enumerate(jobs)] if pool else None
        try:
            for i, (solved_image, prep_cat) in enumerate(jobs):
                try:
                    sexout = futures[i].result() if pool else _extract(i, solved_image, prep_cat)
                    background = parse_sex_background(sexout)
                    if background is None:
                        self.logger.warning(f"SExtractor emitted no Background/RMS summary for {solved_image}")
                    elif images_info is not None:
                        images_info[i].skyval, images_info[i].skysig = background
                    images_info[i].logger.info("Completed sextractor (prep)")
                    self.logger.debug(f"{solved_image}")
                except Exception as e:
                    self.logger.error(f"Sextractor failed for {solved_image}: {e}", AstrometryError.SextractorError)
                    raise AstrometryError.SextractorError(f"Sextractor failed for {solved_image}: {e}") from e
        finally:
            if pool:
                pool.shutdown(cancel_futures=True)

        self.logger.debug(MemoryMonitor.log_memory_usage)

        return output_catalogs

    def run_solve_field(
        self,
        input_catalogs: str | List[str] = None,
        input_images: str | List[str] = None,
        output_images: str | List[str] = None,  # only for input_images
        overwrite: bool = False,
        solvefield_args: list = [],
        timeout=None,
        raise_error: bool = True,
    ) -> bool:
        """Runs astrometry.net's solve-field to determine WCS solution for each image."""
        self.logger.info(f"Start solve-field")
        self.logger.debug(MemoryMonitor.log_memory_usage)

        input_catalogs = (
            atleast_1d(input_catalogs)
            if input_catalogs is not None
            else [ii.prep_cat for ii in self.images_info if ii.sane]
        )  # priority
        input_images = (
            atleast_1d(input_images)
            if input_images is not None
            else [ii.image_path for ii in self.images_info if ii.sane]
        )
        output_images = (
            atleast_1d(output_images)
            if output_images is not None
            else [ii.solved_image for ii in self.images_info if ii.sane]
        )
        self.logger.debug(f"input_catalogs: {input_catalogs}")
        self.logger.debug(f"input_images: {input_images}")
        self.logger.debug(f"output_images: {output_images}")

        timeout = timeout or self.config_node.astrometry.solvefield_timeout

        if not input_catalogs and not input_images:
            raise ValueError("Either input_catalogs or input_images must be provided for run_solve_field")

        # solved_flag_files = [swap_ext(input, ".solved") for input in input_catalogs or input_images]

        # filtered_data = [
        #     (inp, out)
        #     for inp, out, solved_flag_file in zip(input_images, output_images, solved_flag_files)
        #     if not os.path.exists(solved_flag_file)
        # ]

        # if not filtered_data:
        #     self.logger.info("All input images have already been solved. Exiting solve-field.")
        #     return

        # input_images, output_images = zip(*filtered_data)

        # if self.queue:
        #     self._submit_task(
        #         external.solve_field,
        #         input_image=input_images,
        #         output_image=output_images,
        #         # dump_dir=self.path_astrometry,
        #         pixscale=self.path.pixscale,  # PathHandler brings pixscale from NameHandler
        #     )
        # else:
        solvefield_success = True
        solvefield_wcs_list = []
        solved_input_catalogs = []
        if input_catalogs:
            # input_catalogs may be any subset of self.images_info, so each one owns its ImageInfo and pixscale
            images_info_by_prep_cat = {ii.prep_cat: ii for ii in self.images_info}
            for i, slink in enumerate(input_catalogs):
                image_info = images_info_by_prep_cat.get(slink)
                if image_info is None:
                    raise AstrometryError.ValueError(f"No input image matches the given catalog: {slink}")
                if os.path.exists(swap_ext(slink, ".solved")):
                    self.logger.info(f"Solve-field already run: {swap_ext(slink, '.solved')}. Skipping...")
                    continue
                try:
                    wcs_file = external.solve_field(
                        input_catalog=slink,
                        # dump_dir=self.path_astrometry,
                        pixscale=image_info.pixscale,
                        overwrite=overwrite,
                        solvefield_args=solvefield_args,
                        timeout=timeout,
                    )
                    image_info.logger.info("Completed solve-field")
                    self.logger.debug(f"Solve-field input: {slink}, output: {wcs_file}")
                    solved_input_catalogs.append(slink)
                    image_info.sip_wcs = wcs_file
                    image_info.logger.debug(f"Updated sip_wcs: {wcs_file}")
                    solvefield_wcs_list.append(wcs_file)
                except SolveFieldError as solvefield_error:
                    solvefield_success = False
                    self.logger.warning(
                        f"Solve-field failed: {solvefield_error}", AstrometryError.SolveFieldGenericError
                    )
                    if raise_error:
                        raise AstrometryError.SolveFieldGenericError(f"Solve-field failed: {solvefield_error}")

        elif input_images:  # this is deprecated. just for code reuse.
            raise AstrometryError.NotImplementedError("input_images for run_solve_field is deprecated")
            assert len(input_images) == len(output_images)
            for i, (slink, sfile, pixscale) in enumerate(zip(input_images, output_images, self.path.pixscale)):
                if os.path.exists(swap_ext(slink, ".solved")):
                    self.logger.info(f"Solve-field already run: {swap_ext(slink, '.solved')}. Skipping...")
                    continue
                external.solve_field(
                    input_image=slink,
                    output_image=sfile,
                    # dump_dir=self.path_astrometry,
                    pixscale=pixscale,
                    overwrite=overwrite,
                    solvefield_args=solvefield_args,
                    timeout=timeout,
                )
                self.logger.info(f"Completed solve-field for {os.path.basename(slink)}")
                self.logger.debug(f"Solve-field input: {slink}, output: {sfile}")
        else:
            raise AstrometryError.ValueError("Neither input_catalogs nor input_images provided for run_solve_field")

        self.logger.debug(MemoryMonitor.log_memory_usage)

        if solved_input_catalogs:
            self.update_catalog(solved_input_catalogs, solvefield_wcs_list, wcs_type="solve-field")

        return solvefield_success

    @staticmethod
    def scamp_catalogs(
        catalogs: List[str],
        manifest: str,
        *,
        timeout: int,
        path_ref_scamp: str = None,
        astrefcat: str = None,
        scampconfig: str = None,
        scamp_args: str = None,
        scamp_preset: Literal["prep", "main"] = "main",
        ahead: str = None,
        logger: Logger = None,
        overwrite: bool = False,
    ) -> List[str]:
        """One SCAMP run over every catalog listed in *manifest* (a joint solution); returns the .head beside each."""
        with open(manifest, "w") as f:
            for catalog in catalogs:
                f.write(f"{catalog}\n")
        return external.scamp(
            manifest,
            path_ref_scamp=path_ref_scamp,
            local_astref=astrefcat,
            scampconfig=scampconfig,
            scamp_args=scamp_args,
            scamp_preset=scamp_preset,
            ahead=ahead,
            timeout=timeout,
            logger=logger,
            overwrite=overwrite,
        )

    @staticmethod
    def ensure_astrefcat(astrefcat: str, image: str, path: PathHandler, logger: Logger = None) -> str:
        """Generate the Gaia reference catalog at *astrefcat* around the image center when it does not exist."""
        if not os.path.exists(astrefcat):
            image_info = ImageInfo.from_fits(image, path, logger)
            get_refcat_gaia(
                output_path=astrefcat,
                ra=image_info.racent,
                dec=image_info.decent,
                naxis1=image_info.naxis1,
                naxis2=image_info.naxis2,
                pixscale=image_info.pixscale,
            )
        return astrefcat

    @staticmethod
    def evaluate_wcs_headers(
        images: List[str],
        catalogs: List[str],
        headers: List[fits.Header],
        refcat: Table,
        *,
        matched_catalog_paths: List[str],
        match_radius: float,
        logger: Logger = None,
        num_sci: int = 200,
        num_ref: int = 200,
        isep: bool = True,
        use_threading: bool = True,
    ) -> List[List[Tuple[str, Any, str]]]:
        """WCS quality cards per frame for the WCS carried by *headers*: reference separations, then internal ones."""

        def _one(idx: int):
            header = headers[idx]
            wcs = WCS(header)
            H, W = int(header["NAXIS2"]), int(header["NAXIS1"])
            fov_ra, fov_dec = get_fov_quad(wcs, W, H)
            # the catalog's ALPHA/DELTA carry the frame's own WCS; the evaluated one must set the sky positions
            objects = Table(fits.getdata(catalogs[idx], ext=2))
            objects["ALPHA_J2000"], objects["DELTA_J2000"] = wcs.all_pix2world(
                objects["X_IMAGE"], objects["Y_IMAGE"], 1
            )
            return idx, evaluate_single_wcs(
                image=images[idx],
                ref_cat=refcat,
                source_cat=objects,
                date_obs=header["DATE-OBS"],
                wcs=wcs,
                H=H,
                W=W,
                match_radius=match_radius,
                fov_ra=fov_ra,
                fov_dec=fov_dec,
                matched_catalog_path=matched_catalog_paths[idx],
                plot_save_path=None,
                num_sci=num_sci,
                num_ref=num_ref,
                ds9_region=False,
                logger=logger,
                overwrite=True,
                id=os.path.basename(images[idx]),
            )

        results = [None] * len(images)
        if use_threading and len(images) > 1:
            workers = min(len(images), max(1, int(os.cpu_count() / 2)))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wcs_eval") as ex:
                for idx, result in ex.map(_one, range(len(images))):
                    results[idx] = result
        else:
            for idx in range(len(images)):
                results[idx] = _one(idx)[1]
        internal = [(None, None)] * len(images)
        if isep and len(images) > 1:
            sep_stats_list, match_stats_list = evaluate_joint_wcs([r.matched for r in results])
            internal = list(zip(sep_stats_list, match_stats_list))
        return [
            wcs_eval_cards(
                r.rsep_stats,
                r.image_stats,
                r.corner_stats,
                r.radial_stats,
                sep,
                match,
                name=os.path.basename(image),
                logger=logger,
            )  # fmt: skip
            for r, (sep, match), image in zip(results, internal, images)
        ]

    def run_scamp(
        self,
        images_info: ImageInfo | List[ImageInfo] = None,
        joint: bool = True,
        astrefcat: str = None,
        path_ref_scamp: str = None,
        scampconfig: str = None,
        scamp_preset: Literal["prep", "main"] = "prep",
        scamp_args: str = None,
        apply_wcs_to_catalog: bool = True,
        overwrite: bool = False,
        timeout: int = None,  # seconds
        raise_error: bool = True,
    ) -> bool:
        """
        Wrapper of external.scamp.
        Handles parallel/joint run with default input self.images_info

        Args:
            images_info: Single ImageInfo or list of ImageInfo objects. If None, uses all sane images.
        """
        start_time = time.time()
        from .utils import get_adaptive_scamp_timeout

        # Convert to list and filter to sane images
        if images_info is None:
            images_info = [ii for ii in self.images_info if ii.sane]
        else:
            images_info = atleast_1d(images_info)
            images_info = [ii for ii in images_info if ii.sane]

        if not images_info:
            self.logger.warning("run_scamp: no sane images to process, skipping")
            return False

        timeout = timeout or get_adaptive_scamp_timeout(
            self.config_node.astrometry.scamp_timeout, max(ii.n_det for ii in images_info)
        )

        input_catalogs = [ii.prep_cat for ii in images_info]
        self.logger.info(
            f"Start {'joint' if joint else 'individual'} {scamp_preset} scamp for {len(input_catalogs)} catalog(s)"
        )
        self.logger.debug(f"Scamp input catalogs: {input_catalogs}")
        self.logger.debug(MemoryMonitor.log_memory_usage)

        # path for scamp refcat download
        path_ref_scamp = path_ref_scamp or self.path.astrometry.ref_query_dir

        # use local astrefcat if tile obs

        scamp_success = True
        solved_input_catalogs = []
        solved_heads = []
        scamp_error = None  # Initialize to track errors

        # joint scamp
        if joint:
            try:
                joint_astrefcat = astrefcat or self.joint_epoch_astrefcat(images_info)
                self.logger.debug(f"Using astrefcat: {joint_astrefcat}")
                solved_heads = self.scamp_catalogs(
                    input_catalogs,
                    self.path.astrometry.factory.scamp_input_manifest,
                    path_ref_scamp=path_ref_scamp,
                    astrefcat=joint_astrefcat,
                    scampconfig=scampconfig,
                    scamp_args=scamp_args,
                    scamp_preset=scamp_preset,
                    ahead=self.config_node.astrometry.ahead_file,
                    timeout=timeout,
                    logger=self.logger,
                    overwrite=overwrite,
                )
                self.logger.debug(f"Joint run solved_heads: {solved_heads}")
                solved_input_catalogs = input_catalogs
            except ScampError as _e:
                scamp_error = _e
                scamp_success = False
                self.logger.warning(f"Error during joint scamp: {scamp_error}", AstrometryError.ScampGenericError)
                if raise_error:
                    raise AstrometryError.ScampGenericError(f"Error during joint scamp: {scamp_error}") from scamp_error

        # individual, parallel: TODO: get the return code to except errors
        # not used. QueueManager deprecated.
        # elif self.queue:
        #     self.logger.warning(
        #         f"Parallel SCAMP is not supported anymore. Use sequential run instead.",
        #         AstrometryError.NotImplementedError,
        #     )
        #     self._submit_task(
        #         external.scamp,
        #         input_catalogs,
        #         path_ref_scamp=path_ref_scamp,
        #         local_astref=astrefcat,
        #         scampconfig=scampconfig,
        #         scamp_args=scamp_args,
        #         scamp_preset=scamp_preset,
        #         timeout=timeout,
        #         logger=self.logger,
        #         overwrite=overwrite,
        #     )
        #     solved_heads = self.queue.results[0]
        #     self.logger.debug(f"Parallel run solved_heads: {solved_heads}")

        # individual, sequential
        else:
            solved_heads = []
            solved_input_catalogs = []
            scamp_success_list = [True] * len(images_info)
            scamp_error = None
            for i, (image_info, precat) in enumerate(zip(images_info, input_catalogs)):
                try:
                    local_astref = astrefcat or self.epoch_astrefcat(image_info)
                    self.logger.debug(f"Using astrefcat: {local_astref}")
                    solved_head = external.scamp(
                        precat,
                        path_ref_scamp=path_ref_scamp,
                        local_astref=local_astref,
                        scampconfig=scampconfig,
                        scamp_args=scamp_args,
                        scamp_preset=scamp_preset,
                        ahead=self.config_node.astrometry.ahead_file,
                        timeout=timeout,
                        logger=self.logger,
                        overwrite=overwrite,
                    )
                    solved_heads.extend(solved_head)
                    solved_input_catalogs.append(precat)
                    self.logger.debug(f"Completed scamp for {precat}")
                    self.logger.debug(f"Individual run solved_heads: {solved_heads}")
                except ScampError as _e:
                    scamp_error = _e
                    scamp_success_list[i] = False
                    image_info.logger.warning(
                        f"Error during individual scamp for {os.path.basename(image_info.image_path)}: {scamp_error}",
                        AstrometryError.ScampGenericError,
                    )

            # Raise error if all images fail
            scamp_success = any(scamp_success_list)
            if not scamp_success:
                error_msg = f"All images' SCAMP WCS solutions are invalid"
                if scamp_error is not None:
                    error_msg += f": {scamp_error}"
                if raise_error:
                    self.logger.error(
                        error_msg,
                        AstrometryError.InvalidWcsSolutionError,
                    )
                    raise AstrometryError.InvalidWcsSolutionError(error_msg)
                else:
                    self.logger.warning(
                        f"{error_msg}, continuing for solve-field...",
                        AstrometryError.InvalidWcsSolutionError,
                    )

        # back up prep solutions in a different name. The original name must be accessible by ImageInfo.head
        if scamp_preset != "main":
            for i, head in enumerate(solved_heads):
                backup_head = unique_filename(add_suffix(head, "prep"))
                shutil.copy(head, backup_head)
                # solved_heads[i] = backup_head
                self.logger.debug(f"Backed up prep head {head} to {backup_head}")

        if apply_wcs_to_catalog and solved_input_catalogs:
            self.update_catalog(solved_input_catalogs, solved_heads)
            self.logger.info(f"Updated catalogs with solved heads")

        self.logger.info(f"Completed {scamp_preset} scamp in {time_diff_in_seconds(start_time)} seconds")
        self.logger.debug(MemoryMonitor.log_memory_usage)

        return scamp_success

    def update_catalog(
        self,
        input_catalogs: List[str],
        solved_heads: List[str],
        wcs_type: Literal["scamp", "solve-field"] = "scamp",
        update_fwhm: bool = False,
    ) -> None:
        """
        Update catalog with solved heads.
        Currently only updates RA/Dec.
        FWHM_WORLD not updated.
        """
        input_catalogs = input_catalogs or [ii.prep_cat for ii in self.images_info if ii.sane]
        # solved_head or image_info.sip_wcs
        solved_heads = solved_heads or [ii.solved_head for ii in self.images_info if ii.sane]
        self.logger.debug(f"updating_catalog - input_catalogs: {input_catalogs}, solved_heads: {solved_heads}")
        assert len(input_catalogs) == len(solved_heads)

        for input_catalog, solved_head in zip(input_catalogs, solved_heads):
            # update wcs in LDAC_IMHEAD
            image_header = fitsrec_to_header(
                fits.getdata(input_catalog, ext=1)
            )  # assuming LDAC_IMHED is the second extension
            image_header = strip_wcs(image_header)  # strip the previous WCS

            if wcs_type == "scamp":
                self.logger.debug(f"Updating catalog {input_catalog} with scamp WCS from {solved_head}")
                wcs_header = read_scamp_header(solved_head)
            elif wcs_type == "solve-field":
                self.logger.debug(f"Updating catalog {input_catalog} with solve-field WCS from {solved_head}")
                wcs_header = fits.getheader(solved_head)
                for key in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "COMMENT", "HISTORY"):
                    wcs_header.remove(key, ignore_missing=True, remove_all=True)
            else:
                raise AstrometryError.ValueError(f"Invalid WCS type: {wcs_type}")
            image_header.update(wcs_header)

            # update coordinates in LDAC_OBJECT
            # wcs = WCS(image_header)  # not the same as the scamp header
            wcs = WCS(wcs_header)  # wcs = read_scamp_header(solved_head, return_wcs=True)
            tbl = Table.read(input_catalog, hdu=2)  # assuming LDAC_OBJECT is the third extension
            ra, dec = wcs.all_pix2world(tbl["X_IMAGE"], tbl["Y_IMAGE"], 1)
            tbl["ALPHA_J2000"] = ra
            tbl["DELTA_J2000"] = dec

            if update_fwhm:  # TODO
                raise AstrometryError.NotImplementedError("Updating FWHM_WORLD is under development. Skipping...")
                self.logger.debug("Updating FWHM_WORLD is under development. Skipping...")
                # tbl["FWHM_WORLD"] = something
                pass

            # update (overwrite) the catalog
            write_ldac(image_header, tbl, input_catalog)  # internally c script with cfitsio
            self.logger.debug(f"Updated catalog {input_catalog} with {solved_head}")

    def evaluate_solution(
        self,
        images_info: ImageInfo | List[ImageInfo] = None,
        plot: bool = True,
        isep: bool = True,
        suffix: str = "wcs",
        num_sci: int = 200,
        num_ref: int = 200,
        use_threading: bool = True,
        export_eval_cards: bool = False,
        scamp_preset: Literal["prep", "main"] = "prep",  # for determining error
        overwrite: bool = True,
    ) -> None:
        """Evaluate the solution. This was developed in lack of latest scamp version."""
        self.logger.debug("Start evaluate_solution")

        images_info = atleast_1d(images_info or [ii for ii in self.images_info if ii.sane])
        input_images = [ii.image_path for ii in images_info]
        prep_cats = [ii.prep_cat for ii in images_info]

        try:
            refcat = Table.read(self.config_node.astrometry.local_astref, hdu=2)
        except Exception as e:
            self.logger.warning(
                f"Failed to read reference catalog {self.config_node.astrometry.local_astref} for evaluation: {e}",
                AstrometryError.FileNotFoundError,
            )
            refcat = None

        def _eval_one(idx: int):
            "threading helper"
            input_image = input_images[idx]
            image_info = images_info[idx]
            image_info.reset_evaluation()  # the metrics describe the WCS evaluated last, or nothing
            prep_cat = prep_cats[idx]

            plot_path = unique_filename(
                collapse(image_info.path.astrometry.figures.evaluation_plot(suffix), raise_error=True)
            )

            # update FOV polygon to ImageInfo. It will be cached and put into final image header later
            try:
                image_info.logger.debug(f"Updating FOV polygon for {image_info.image_path}")
                image_info.fov_ra, image_info.fov_dec = get_fov_quad(
                    image_info.wcs, image_info.naxis1, image_info.naxis2
                )
                image_info.logger.debug(f"Updated FOV polygon. RA: {image_info.fov_ra}, Dec: {image_info.fov_dec}")
            except Exception as e:
                image_info.logger.error(
                    f"Failed to update FOV polygon for {image_info.image_path}: {e}",
                    AstrometryError.UnknownError,
                    exc_info=True,
                )

            try:
                eval_result = evaluate_single_wcs(
                    image=input_image,
                    ref_cat=image_info.astref_table if image_info.astref_table is not None else refcat,
                    source_cat=prep_cat,
                    matched_catalog_path=collapse(image_info.path.astrometry.factory.matched_catalog, raise_error=True),
                    date_obs=image_info.dateobs,
                    wcs=image_info.wcs,
                    H=image_info.naxis2,
                    W=image_info.naxis1,
                    fov_ra=image_info.fov_ra,
                    fov_dec=image_info.fov_dec,
                    plot_save_path=plot_path if plot else None,
                    num_sci=num_sci,
                    num_ref=num_ref,
                    match_radius=self.config_node.astrometry.eval_match_radius,
                    cutout_size=30,
                    logger=image_info.logger,
                    overwrite=overwrite,
                )

            except Exception as e:
                image_info.logger.error(
                    f"Failed to evaluate solution for {input_image}: {e}",
                    AstrometryError.SolutionEvaluationFailed,
                    exc_info=True,
                )
                raise AstrometryError.SolutionEvaluationFailedError(
                    f"Failed to evaluate solution for {os.path.basename(input_image)}: {e}"
                ) from e
            return idx, eval_result

        def _apply(idx: int, eval_result: EvaluationResult):
            """apply helper to avoid code duplication"""
            matched = eval_result.matched
            rsep_stats = eval_result.rsep_stats
            corner_stats = eval_result.corner_stats
            image_stats = eval_result.image_stats
            radial_stats = eval_result.radial_stats

            if scamp_preset == "main" and rsep_stats.unmatched_fraction == 1.0:
                self.logger.error(
                    f"Unmatched fraction is 1.0 for {input_images[idx]}. "
                    f"Check the initial WCS guess or the reference catalog.",
                    AstrometryError.InvalidWcsSolution,
                )
                raise AstrometryError.InvalidWcsSolution(f"Unmatched fraction is 1.0 for {input_images[idx]}")

            info = images_info[idx]
            info.matched_catalog = matched
            info.rsep_stats = rsep_stats
            info.corner_stats = corner_stats
            info.image_stats = image_stats
            info.radial_stats = radial_stats
            self.logger.debug(f"Evaluated solution for {input_images[idx]}")
            return

        def _produce_sequential():
            for idx in range(len(input_images)):
                yield _eval_one(idx)  # yield makes a generator

        def _produce_parallel():
            max_workers = min(len(input_images), int(os.cpu_count() / 2))
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="wcs_eval") as ex:
                futures = {ex.submit(_eval_one, idx): idx for idx in range(len(input_images))}
                for fut in as_completed(futures):
                    yield fut.result()

        # Single evaluation (external rms)
        producer = _produce_parallel if use_threading else _produce_sequential
        for idx, bundle in producer():
            _apply(idx, bundle)

        # Optional joint evaluation (internal rms)
        comparable = [ii for ii in images_info if len(ii.matched_catalog)]
        if len(comparable) > 1 and isep:
            isep_stats_list, match_stat_list = evaluate_joint_wcs([ii.matched_catalog for ii in comparable])
            for image_info, internal_sep_stats, match_stats in zip(comparable, isep_stats_list, match_stat_list):
                image_info.set_internal_sep_stats(internal_sep_stats)
                image_info.set_internal_match_stats(match_stats)

        if export_eval_cards:
            for image_info, prep_cat in zip(images_info, prep_cats):
                cards = image_info.wcs_eval_cards
                text_path = unique_filename(
                    collapse(image_info.path.astrometry.factory.evaluation_cards(suffix), raise_error=True)
                )
                with open(text_path, "w") as f:
                    f.write(fits.Header(cards).tostring(sep="\n"))

        self.logger.debug(f"Completed evaluate_solution")
        self.logger.debug(MemoryMonitor.log_memory_usage)

    # def update_qa_config(self) -> None:
    #     """Update the QA configuration."""
    #     self.config_node.qa.ellipticity = [image_info.ellipticity for image_info in self.images_info]
    #     self.config_node.qa.seeing = [image_info.seeing for image_info in self.images_info]
    #     self.config_node.qa.pa = [fits.getheader(img)["ROTANG"] for img in self.input_images]
    #     self.logger.debug(f"SEEING     : {self.config_node.qa.seeing:.3f} arcsec")
    #     self.logger.debug(f"ELLIPTICITY: {self.config_node.qa.ellipticity:.3f}")
    #     self.logger.debug(f"PA         : {self.config_node.qa.pa:.3f} deg")

    def update_header(
        self,
        inims: List[str] = None,
        heads: List[str] = None,
        reset_image_header: bool = True,
        add_polygon_info: bool = True,
        add_version: bool = True,
    ) -> None:
        """
        Updates WCS solutions found by SCAMP to original FITS image files

        Args:
            files: Paths to solved FITS files
            inims: Paths to original input images
            links: Paths to symbolic links (need for use_missfits)
            use_missfits: Whether to use missfits for updates
        """

        # exclude images rejected by early QA
        heads = heads or [ii.solved_head for ii in self.images_info if ii.sane]
        inims = inims or [ii.image_path for ii in self.images_info if ii.sane]
        self.logger.info(f"Updating WCS to header(s) of {len(heads)} image(s)")
        assert len(heads) == len(inims)

        sane_images_info = [ii for ii in self.images_info if ii.sane]
        for image_info, solved_head, target_fits in zip(sane_images_info, heads, inims):
            solved_header = read_scamp_header(solved_head)

            polygon_header = polygon_info_header(image_info) if add_polygon_info else []
            qa_cards = [card for card in polygon_header if card[0] in ("PNTGDEV", "PADEV")]
            failed = [
                card[0]
                for card in qa_cards
                if not self.apply_qa_criteria(header={card[0]: card[1]}, dtype=ASTROMETRY_SPEC.name)
            ]
            if failed:
                image_info.SANITY = False
                image_info.logger.warning(
                    f"SANITY F by {', '.join(failed)}: "
                    + ", ".join(f"{k}={v}" for k, v, _ in qa_cards)
                    + f" ({os.path.basename(target_fits)})"
                )
            padev = next((card[1] for card in qa_cards if card[0] == "PADEV"), None)
            if padev is not None and padev > MAX_PADEV:
                image_info.logger.warning(
                    f"Field rotated {padev:.1f} deg from the target position angle: check the camera mount"
                    + f" ({os.path.basename(target_fits)})"
                )

            if add_version:
                from .. import __version__

                tmp_header = fits.Header([("PIPE_VER", str(__version__), "Last Run Sciproc Pipeline Version")])
                tmp_header.update(solved_header)
                solved_header = tmp_header

            if image_info.wcs_evaluated:
                # solved_header.update(image_info.wcs_eval_cards)  # this removes duplicate COMMENT cards
                self.logger.debug(
                    f"WCS evaluation cards:\n WCS evaluation cards:\n\t"
                    + fits.Header(image_info.cards).tostring(sep="\n\t")
                )
                solved_header.extend(image_info.cards)
                self.logger.debug(f"WCS evaluation has been added to {target_fits}")
            else:
                self.logger.debug(f"WCS evaluation is missing for {target_fits}")

            if add_polygon_info:
                # solved_header.update(polygon_header)
                solved_header.extend(polygon_header)

            if image_info.ntrailpx is not None:  # absent card = never evaluated, 0 = evaluated and clear
                solved_header.append(("NTRAILPX", image_info.ntrailpx, "Pixels masked as satellite trail"))

            if image_info.skysig is not None:  # prep-run values; single photometry's main run overwrites both
                solved_header.append(("SKYVAL", round(image_info.skyval, 6), "SKY MEDIAN VALUE"))
                solved_header.append(("SKYSIG", round(image_info.skysig, 6), "SKY SIGMA VALUE"))

            # reset the image header after preparing the new content
            if reset_image_header:
                self.reset_headers(target_fits)

            if failed:  # drops an INSPCOMM beside a sanity T, as every machine rejection does
                machine_reject(target_fits, ASTROMETRY_SPEC.name)

            # update the header, consuming the COMMENT padding
            update_padded_header(target_fits, solved_header)

    # not used
    def _submit_task(self, func: callable, items: List[Any], **kwargs: Any) -> None:
        """Submit tasks to the queue manager for parallel processing.

        Handles task submission and monitoring for parallel processing operations.
        Automatically assigns appropriate priorities and resource requirements.

        Args:
            func: Function to execute
            items: Items to process
            **kwargs: Additional arguments for the function
        """
        from ..services.queue import Priority

        task_ids = []

        for i, item in enumerate(items):
            if type(item) is not tuple:
                item = (item,)

            # build per‐item kwargs: if the original kwarg is a list/tuple,
            # grab its i-th element, otherwise pass it through unchanged
            per_item_kwargs = {
                key: (value[i] if isinstance(value, (list, tuple)) else value) for key, value in kwargs.items()
            }

            task_id = self.queue.add_task(
                func,
                args=item,
                kwargs=per_item_kwargs,
                priority=Priority.MEDIUM,
                gpu=False,
                task_name=f"{func.__name__}_{i}",  # Dynamic task name
            )
            task_ids.append(task_id)

        self.queue.wait_until_task_complete(task_ids)


# TODO: use frozen for initial header info
@dataclass
class ImageInfo:
    """
    Stores information needed for astrometry.
    Pristine image header + derived information in Astrometry.

    The goal is to load all required header information once and keep it frozen.
    It helps generate new header cards to be added to the images' headers.
    """

    # paths
    image_path: str
    path: PathHandler
    logger: Logger
    id: str

    # Header information
    dateobs: str  # Observation date/time
    naxis1: int  # Image width
    naxis2: int  # Image height
    racent: float  # RA of image center
    decent: float  # DEC of image center
    xcent: float  # X coordinate of image center
    ycent: float  # Y coordinate of image center
    n_binning: int  # Binning factor
    pixscale: float  # Pixel scale [arcsec/pix]
    filter: str  # Filter
    exptime: float  # Exposure time [s]
    egain: float  # [e-/ADU]

    # WCS solution
    sip_wcs: Optional[str] = field(default=None)

    # FOV polygon
    fov_ra: list = field(default=None)
    fov_dec: list = field(default=None)

    # WCS evaluation parameters
    # ref_max_mag: Optional[float] = field(default=None)
    # sci_max_mag: Optional[float] = field(default=None)
    # num_ref_sources: Optional[int] = field(default=None)
    # unmatched_fraction: Optional[float] = field(default=None)
    # subpixel_fraction: Optional[float] = field(default=None)
    # subsecond_fraction: Optional[float] = field(default=None)

    # matched catalog itself
    matched_catalog: Optional[Table] = field(default=None)

    # evaluation results
    rsep_stats: Optional[RSEPStats] = field(default=None)
    corner_stats: Optional[CornerStats] = field(default=None)
    image_stats: Optional[ImageStats] = field(default=None)
    radial_stats: Optional[RadialStats] = field(default=None)

    # Internal separation statistics (between multiple images)
    internal_sep_min: Optional[float] = field(default=None)
    internal_sep_max: Optional[float] = field(default=None)
    internal_sep_rms: Optional[float] = field(default=None)
    internal_sep_q1: Optional[float] = field(default=None)
    internal_sep_q2: Optional[float] = field(default=None)
    internal_sep_q3: Optional[float] = field(default=None)
    internal_match_counts: Optional[list] = field(default=None)
    internal_match_recall: Optional[list] = field(default=None)

    _joint_cards_are_up_to_date = False  # prevent single and joint eval cards coming from different solutions
    _internal_sep_stats: Optional[dict] = field(default=None)
    _internal_match_stats: Optional[dict] = field(default=None)

    # early qa
    n_star: Optional[int] = field(default=None)
    num_frac: Optional[float] = field(default=None)
    n_det: Optional[int] = field(default=None)
    SANITY: Optional[bool] = field(default=True)
    ntrailpx: Optional[int] = field(default=None)
    skyval: Optional[float] = field(default=None)
    skysig: Optional[float] = field(default=None)
    # epoch-propagated refcat and target pointing
    astref_table: Optional[Table] = field(default=None)
    epoch_astrefcat: Optional[str] = field(default=None)
    objctra: Optional[str] = field(default=None)
    objctdec: Optional[str] = field(default=None)
    # late qa
    # UNMATCH, PA_ALIGN, ELLIPMN, ELLIPSTD

    @cached_property
    def soft_link_to_input_image(self) -> str:
        """lazy creation; cached property to avoid duplicate creation"""
        soft_link = self.path.astrometry.factory.soft_link
        force_symlink(self.image_path, soft_link)
        self.logger.debug(f"Soft link created: {self.image_path} -> {soft_link}")
        return soft_link

    @property
    def prep_cat(self) -> str:
        """sextractor output (FITS-LDAC)"""
        return self.path.astrometry.factory.catalog  # relying on AutoCollapseMixin for str return

    @property
    def solved_image(self) -> str:
        """solve-field output"""
        return collapse(self.path.astrometry.factory.solvefield_image, raise_error=True)

    @property
    def solved_head(self) -> str:
        """scamp output"""
        return collapse(self.path.astrometry.factory.solved_head, raise_error=True)

    def __repr__(self) -> str:
        """Returns a string representation of the ImageInfo."""
        return ",\n".join(f"  {k}: {v}" for k, v in self.__dict__.items() if not k.startswith("_"))

    def get(self, key, default=None):
        return getattr(self, key, default)

    @classmethod
    def from_fits(cls, image_path: str, path: PathHandler = None, logger: Logger = None, id: str = None) -> ImageInfo:
        """
        Parses image information from a FITS header.
        path is used to create a new PathHandler with the same settings but different input.
        """

        logger = logger or Logger(name="Astometry ImageInfo Logger")
        if not path:
            path = PathHandler(input=image_path)
            logger.warning("ImageInfo didn't inherit parent PathHandler's settings. Using defaults...")

        hdr = fits.getheader(image_path)

        x, y = hdr["NAXIS1"], hdr["NAXIS2"]
        # Center coord for reference catalog query
        xcent = (x + 1) / 2.0
        ycent = (y + 1) / 2.0
        n_binning = hdr["XBINNING"]
        assert n_binning == hdr["YBINNING"]
        pixscale = n_binning * PIXSCALE

        # wcs = WCS(image_path)
        # racent, decent = wcs.all_pix2world(xcent, ycent, 1)
        # racent = float(racent)
        # decent = float(decent)

        # if solved
        # if "CTYPE1" not in hdr.keys():
        #     raise PipelineError("Check Astrometry solution: no WCS information for Photometry")

        return cls(
            image_path=image_path,
            path=path.replace(input=image_path),
            logger=logger,
            id=id or "[1/?]",
            dateobs=hdr["DATE-OBS"],  # Time(hdr["DATE-OBS"], format="isot")
            naxis1=x,
            naxis2=y,
            racent=Angle(hdr["RA"], unit="deg").deg,  # mount-reported RA. Desired RA is OBJCTRA.
            decent=Angle(hdr["DEC"], unit="deg").deg,
            xcent=xcent,
            ycent=ycent,
            n_binning=n_binning,
            pixscale=pixscale,
            filter=hdr["FILTER"],
            exptime=hdr["EXPTIME"],
            egain=hdr["EGAIN"],
            objctra=hdr.get(HEADER_KEY_MAP["ra"]),
            objctdec=hdr.get(HEADER_KEY_MAP["dec"]),
        )

    @property
    def epoch(self) -> float:
        return Time(self.dateobs).jyear

    @cached_property
    def coarse_wcs(self):
        pa = 0
        return build_wcs(self.racent, self.decent, self.xcent, self.ycent, self.pixscale, pa, flip=True)

    def set_internal_sep_stats(self, sep_stats: dict) -> None:
        self._joint_cards_are_up_to_date = True
        self._internal_sep_stats = sep_stats
        self.internal_sep_rms_x = sep_stats["rms_x"] if sep_stats["rms_x"] is not None else None
        self.internal_sep_rms_y = sep_stats["rms_y"] if sep_stats["rms_y"] is not None else None
        self.internal_sep_rms = sep_stats["rms"] if sep_stats["rms"] is not None else None
        self.internal_sep_min = sep_stats["min"] if sep_stats["min"] is not None else None
        self.internal_sep_q1 = sep_stats["q1"] if sep_stats["q1"] is not None else None
        self.internal_sep_q2 = sep_stats["q2"] if sep_stats["q2"] is not None else None
        self.internal_sep_q3 = sep_stats["q3"] if sep_stats["q3"] is not None else None
        self.internal_sep_p95 = sep_stats["p95"] if sep_stats["p95"] is not None else None
        self.internal_sep_p99 = sep_stats["p99"] if sep_stats["p99"] is not None else None
        self.internal_sep_max = sep_stats["max"] if sep_stats["max"] is not None else None

    def set_internal_match_stats(self, match_stats: dict) -> None:
        self._internal_match_stats = match_stats
        self.internal_match_counts = match_stats["counts_by_group_size"]  # ex) {2: 70, 3: 180, 1: 16}
        self.internal_match_recall = match_stats["recall"]

    def set_early_qa_stats(
        self,
        sci_cat: str,
        ref_cat: str,
        skysig: float,
        exptime: float = DEFAULT_EXPTIME,
        xp_colors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ):
        """sets self.early_qa_cards"""
        self.n_star = get_num_stars(sci_cat)
        self.logger.info(f"Early QA: NUMSTAR = {self.n_star}")
        if not ref_cat:
            self.logger.error("No refcat to perform early QA. Skipping...")
            return
        if not os.path.exists(ref_cat):
            self.logger.error(f"Refcat {ref_cat} not found. Skipping early QA...")
            return

        with open(os.path.join(REF_DIR, "zeropoints.json"), "r") as f:
            zp_per_filter = json.load(f)
        if self.filter in zp_per_filter:
            zp = zp_per_filter[self.filter]
        else:
            zp = zp_per_filter["unknown"]
            self.logger.warning(
                f"Filter {self.filter} not in zeropoints.json for early QA. Using default: {zp}.",
                exception=AstrometryError.PrerequisiteNotMet,
            )
        # exptime correction
        zp = zp + 2.5 * np.log10(exptime / DEFAULT_EXPTIME)
        # camera gain and binning correction
        zp = zp - 2.5 * np.log10(self.egain / EGAIN_GAIN2750)

        self.num_frac, self.n_det, depth, color_frac = get_source_num_frac(
            sci_cat, ref_cat, sci_zp=zp, skysig=skysig, pixscale=self.pixscale, xp_colors=xp_colors
        )
        if xp_colors is not None and color_frac is None:
            self.logger.warning(
                f"No Gaia XP star brighter than {depth:.2f} in G or mag_{self.filter}. Early QA counts Gaia G as before.",
                exception=AstrometryError.PrerequisiteNotMet,
            )
        self.logger.info(f"Early QA: NUMFRAC = {self.num_frac} (depth {depth:.2f}, XP color fraction {color_frac})")
        return

    @property
    def cards(self) -> List[Tuple[str, float]]:
        return self.early_qa_cards + self.wcs_eval_cards

    @property
    def early_qa_cards(self) -> List[Tuple[str, float]]:
        cards = [
            ("SANITY", self.SANITY, SANITY_COMMENT),
        ]
        if self.SANITY is False:
            cards.append((REJECTION_PROCESS_HEADER_KEY, ASTROMETRY_SPEC.name, "Sci-process that set SANITY to False"))
        cards.append(("NUMSTAR", self.n_star, "Detections SCAMP can fit"))
        cards.append(("NUMFRAC", self.num_frac, "Source number fraction vs Gaia expected"))
        return cards

    @property
    def wcs_evaluated(self) -> bool:
        return self.rsep_stats is not None

    def reset_evaluation(self) -> None:
        """Drop the previous pass's evaluation: matched catalog and the rsep, corner, image and radial statistics."""
        self.matched_catalog = self.rsep_stats = self.corner_stats = self.image_stats = self.radial_stats = None

    @property
    def wcs_eval_cards(self) -> List[Tuple[str, float]]:
        joint = self._joint_cards_are_up_to_date
        return wcs_eval_cards(
            self.rsep_stats,
            self.image_stats,
            self.corner_stats,
            self.radial_stats,
            self._internal_sep_stats if joint else None,
            self._internal_match_stats if joint else None,
            name=self.path.name.basename,
            logger=self.logger,
        )

    @property
    def _single_wcs_eval_cards(self) -> List[Tuple[str, float]]:
        return wcs_eval_cards(
            self.rsep_stats, self.image_stats, self.corner_stats, self.radial_stats,
            name=self.path.name.basename, logger=self.logger,
        )  # fmt: skip

    @property
    def _joint_wcs_eval_cards(self) -> List[Tuple[str, float]]:
        return wcs_eval_cards(
            None, None, internal_sep_stats=self._internal_sep_stats, internal_match_stats=self._internal_match_stats,
            name=self.path.name.basename, logger=self.logger,
        )  # fmt: skip

    # @cached_property  # cache prevents update
    @property
    def wcs(self) -> WCS:
        """Updated every time run_scamp is completed"""
        if os.path.exists(self.solved_head):

            wcs_header = read_scamp_header(self.solved_head)
            return WCS(wcs_header)

        if self.sip_wcs:
            return WCS(fits.getheader(self.sip_wcs))

        # self.logger.warning("Neither self.solved_head nor self.sip_wcs is found in ImageInfo. Using coarse_wcs")
        # return self.coarse_wcs
        raise AstrometryError.InvalidWcsSolutionError(
            f"Neither self.solved_head nor self.sip_wcs found in ImageInfo: {os.path.basename(self.image_path)}"
        )

    @property
    def seeing(self) -> float:
        """seeing from gaia-matched point sources"""
        return np.ma.median(self.matched_catalog["FWHM_WORLD"]) * 3600  # in arcsec

    @property
    def seeing_error(self) -> float:
        return np.ma.std(self.matched_catalog["FWHM_WORLD"]) * 3600

    @property
    def ellipticity(self) -> float:
        return np.ma.median(self.matched_catalog["ELLIPTICITY"])

    @property
    def ellipticity_error(self) -> float:
        return np.ma.std(self.matched_catalog["ELLIPTICITY"])

    @property
    def fit_sep_stats(self):
        """Goodness of fit: WSEP (windowed centroids, what SCAMP fits); RSEP (barycenters) when WSEP is unavailable"""
        if self.rsep_stats is None:
            return None
        return self.rsep_stats.windowed_stats or self.rsep_stats.separation_stats

    @property
    def good(self) -> bool:
        """iteration condition"""
        # not checking unmatched fraction as it's better to exit _iterate_scamp quickly and go to solve-field
        if self.rsep_stats is None or self.fit_sep_stats is None:
            return False
        if self.fit_sep_stats.P95 is None:
            return False
        else:
            return self.fit_sep_stats.P95 < PIXSCALE and (
                self.rsep_stats.unmatched_fraction is None or self.rsep_stats.unmatched_fraction <= 0.9
            )

    @property
    def bad(self) -> bool:
        """iteration condition"""

        # return self.rsep_stats.unmatched_fraction > 0.9 or self.rsep_stats.separation_stats.P95 > 2 * PIXSCALE  # too tight
        if self.rsep_stats is None or self.fit_sep_stats is None:
            return False
        return (self.rsep_stats.unmatched_fraction is not None and self.rsep_stats.unmatched_fraction > 0.9) or (
            self.fit_sep_stats.Q2 is not None and self.fit_sep_stats.Q2 > 2 * PIXSCALE
        )

    @property
    def invalid(self) -> bool:
        if not os.path.exists(self.solved_head):
            return True

        wcs_header = read_scamp_header(self.solved_head)
        if not wcs_header:
            return True

        with open(self.solved_head, "r") as f:
            no_PV_terms = not any("PV1_0" in line for line in f)
        if no_PV_terms:
            return True

        return False

    @property
    def sane(self) -> bool:
        """whether or not to process the image judging by early QA"""
        return self.SANITY is None or self.SANITY
