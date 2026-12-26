import os
import time
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, WCSCOMPARE_ANCILLARY

from ..const import REF_DIR
from ..const.sciproc import COADD_SPEC, SCIPROCESS_REGISTRY
from ..errors import CoaddError, CombineSlotBusyError
from ..config import SciProcConfiguration
from ..path.path import PathHandler
from ..services.setup import BaseSetup
from ..services.utils import acquire_available_gpu, conservative_worker_count, factory_bytes, prune_scratch
from ..const import SCRATCH_RESERVE_GB
from ..config.utils import get_key, get_or_set_key
from ..utils import (
    collapse,
    time_diff_in_seconds,
    get_basename,
    atleast_1d,
    swap_ext,
)
from ..utils.header import update_padded_header_smart
from ..preprocess.utils import get_zdf_from_header_IMCMB
from ..preprocess.plotting import save_fits_as_figures
from .plotting import display_flips, orient_for_raster
from .utils import fill_masked_tiles
from .. import external
from ..services.database.handler import DatabaseHandler, database_failure
from ..services.database.image_qa import ImageQATable
from ..services.checker import Checker
from ..services.version_check import RuntimeVersionMixin

from .coadd_plan import CoaddPlan
from .counts import CoaddCounts
from .const import ZP_KEY
from .header_set import InputHeaderSet
from .background import BackgroundMixin
from .reproject_first import ReprojectFirstCoaddMixin
from .legacy import LegacyCoaddMixin
from .masks import MaskMixin
from .storage import IntermediateStorageMixin
from .swarp import SwarpMixin


warnings.filterwarnings("ignore")


class ImCoadd(
    LegacyCoaddMixin,
    SwarpMixin,
    BackgroundMixin,
    IntermediateStorageMixin,
    MaskMixin,
    ReprojectFirstCoaddMixin,
    BaseSetup,
    DatabaseHandler,
    Checker,
    RuntimeVersionMixin,
):
    _conv_inputs: list[str] | None
    _zdf_cache: dict[str, tuple[str, str, str]]
    _bpmask_cache: dict[str, tuple[str, int, str]]
    _has_detector_bpm = True  # False on stages whose inputs are coadds: there is no detector mask to resolve

    _process_spec = COADD_SPEC
    _process_registry = SCIPROCESS_REGISTRY
    _process_error = CoaddError
    _homogeneous_header_keys = ("OBJECT", "FILTER")
    _input_label = "singles"
    _output_filter = None
    _extra_header_keys = ()
    _max_header_keys = ()
    _proper_requires_interpolation = True
    _combine_slot_max_wait = None  # cli/data_reduction sets COMBINE_SLOT_YIELD_SECONDS; a held slot then defers (rc 3)
    zp_base: float = 23.9  # uJy; flux-scaling reference zero point

    def __init__(
        self,
        config=None,
        logger=None,
        queue=None,
    ) -> None:

        super().__init__(config, logger, queue)
        self.intermediate_storage = None
        self.overwrite = None  # resolved by run(overwrite=...), or by initialize() when used standalone
        self._plan = None  # resolved on first use and by run(): the config is editable until then
        self._deferred_writes = []
        self.logger.process_error = self._process_error

        self.qa_id = None
        DatabaseHandler.__init__(
            self,
            use_database=self.config_node.settings.is_pipeline,
            is_too=self.config_node.settings.is_too,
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
                self._progress_status("configured"),
            )

    def _progress_status(self, suffix: str) -> str:
        return f"{self._process_spec.name}-{suffix}"

    @classmethod
    def from_list(cls, input_images, working_dir=None, image_selection=None, **config_kwargs):
        """use soft link if files are from different directories"""

        for image in input_images:
            if not os.path.exists(image):
                raise FileNotFoundError(f"Input file does not exist: {image}")

        config = SciProcConfiguration.user_config(
            input_images=input_images, working_dir=working_dir, logger=True, **config_kwargs
        )
        if image_selection is not None:
            # must land before construction: __init__ selects the inputs
            config.node.imcoadd.image_selection = image_selection
        return cls(config=config)

    @property
    def sequential_task(self):
        """[(number, name, use_gpu), ...]"""
        return [(1, "run", False)]
        # return [
        #     (1, "initialize", False),
        #     (2, "bkgsub", Filse),
        #     (3, "zpscale", False),
        #     (4, "calculate_weight_map", True),
        #     (5, "apply_bpmask", True),
        #     (6, "joint_registration", False),
        #     (7, "prepare_convolution", False),
        #     (8, "run_convolution", True),
        #     (9, "save_convolved_images", False),
        #     (10, "coadd_with_swarp", False),
        # ]

    @property
    def plan(self) -> CoaddPlan:
        """Run plan, resolved once and cached; ``run()`` re-resolves so config edits before it land."""
        if self._plan is None:
            self._plan = self._coadd_plan()
        return self._plan

    @property
    def _output_single_weight_maps(self) -> bool:
        """Only a daily pipeline run writes the persistent weight beside its singles."""
        settings = self.config_node.settings
        return self.plan.output_single_weight_maps and bool(settings.is_pipeline) and not settings.is_multi_epoch

    @property
    def _measure_empirical_egain(self) -> bool:
        """A daily config measures EGAINEMP; a multi-epoch one reads its singles' cards."""
        return self.plan.empirical_egain_enabled and not self.config_node.settings.is_multi_epoch

    def _record_empirical_egain(self, result: dict) -> None:
        """EGAINEMP and EGAINSD on the snapshot, on the singles of a pipeline run, and one log line."""
        gain, sd = (
            float(f"{v:.6g}") if v is not None and np.isfinite(v) else None for v in (result["gain"], result["sd"])
        )
        cards = {
            "EGAINEMP": (gain, "[e-/ADU] EGAIN from consecutive frame pairs"),
            "EGAINSD": (sd, "[e-/ADU] Std of the pair gains of EGAINEMP"),
        }
        for header in self.input_headers:
            header.update(cards)
        if self.config_node.settings.is_pipeline:
            for single in self.input_images:
                update_padded_header_smart(single, cards)
        self.logger.info(
            f"EGAINEMP {gain} +- {sd} e-/ADU from {result['pairs']} pairs x {result['boxes']} boxes, "
            f"{result['frames']} frames stashed (read-noise fraction {result['read_noise']:.3f}, "
            f"mean raw level {result['level']:.1f} ADU)"
        )

    def run(self, overwrite=False):
        try:
            self.overwrite = self.resolve_overwrite(overwrite)
            self._plan = self._coadd_plan()  # the config is write-through and editable until here
            if self.plan.coadd_routine == "legacy":
                self.legacy_coadd_routine()
            else:
                self.reproject_first_coadd_routine()

            setattr(self.config_node.flag, self._process_spec.name, True)
            self.record_runtime_version()
            self.logger.info(f"'ImCoadd' is Completed in {time_diff_in_seconds(self._st)} seconds")
        except CombineSlotBusyError:
            raise  # not a failure: no error code, the flag stays False, the queue reruns from the coadd
        except Exception as e:
            self.logger.error(f"Error during imcoadd processing: {str(e)}", e, exc_info=True)

            raise
        finally:
            self._drain_deferred_writes()
            self._cleanup_imcoadd_intermediates()
        # self.logger.debug(MemoryMonitor.log_memory_usage)

    def _drain_deferred_writes(self):
        """Finish product writes still pending after a failure; report, never raise."""
        for future in self._deferred_writes:
            try:
                future.result()
            except Exception as e:
                self.logger.error(f"Deferred product write failed: {e}")
        self._deferred_writes = []

    def _reset_run_state(self):
        """Every per-run attribute, in one place: a second run() on the same object must not inherit any of it."""
        self._coadd_completed = False
        self._quality_masks = None
        self._coadd_mask_builder = None
        self._zdf_cache = {}
        self._bpmask_cache = {}
        self._bpmask_coords_cache = {}
        self._badpix_positions_cache = {}
        self._saturated_positions_cache = {}
        self._saturation_map_cache = {}
        self._coadd_counts = CoaddCounts()
        self._manifest = None
        self._joint_wcs_head_of = {}
        self._single_of = {}
        self._deferred_writes = []
        self._bpmid_of = {}
        self._imageid_of = {}
        self._output_wcs_id = None
        self._prereprojection_types = {}
        self._prereprojection_done = {}
        self._prereprojection_models = []

    def initialize(self, overwrite=False):
        self._st = time.time()
        self._reset_run_state()
        if overwrite or self.overwrite is None:
            self.overwrite = self.resolve_overwrite(overwrite)
        self.logger.info(f"Start 'ImCoadd'")
        local_input_images = get_key(self.config_node.imcoadd, "input_images")
        self.input_images = (
            local_input_images
            if local_input_images is not None  # local_input_images can be an empty list
            else self.config_node.input.calibrated_images
        )
        self.apply_sanity_filter_and_report(current_process=self._process_spec, overwrite=self.overwrite)
        if not self.input_images:
            self.logger.error(
                "No Input for ImCoadd",
                self._process_error.EmptyInputAfterSanityRejection,
            )
            raise self._process_error.EmptyInputAfterSanityRejection("No Input for ImCoadd")
        # if rejected, let the input remain so that a rerun has a change to reevaluate SANITY

        if str(get_key(self.config_node.imcoadd, "coadd_mode") or "").lower() == "proper":
            self._validate_proper_mode()
        self._prune_factory_scratch()
        self.select_input_images()  # may drop inputs, so it precedes the snapshot and resync
        # Single read of every kept header; all aggregates/coadd_header live on this snapshot.
        self.input_headers = InputHeaderSet.from_files(self.input_images)
        if self._output_filter is not None:
            self.input_headers.output_filter = self._output_filter
        self.input_headers.pinned_center = get_key(self.config_node.imcoadd, "deprojection_center")
        self.input_headers.input_label = self._input_label
        self.input_headers.extra_core_keys = self._extra_header_keys
        self.input_headers.max_core_keys = self._max_header_keys
        self.input_headers.selection_metrics = self._selection_meta
        self.input_headers.coadd_provenance = self._coadd_provenance()
        self.input_headers.multi_epoch = bool(self.config_node.settings.is_multi_epoch)
        self._imageid_of = dict(zip(self.input_images, self.input_headers.values("IMAGEID")))

        self._recreate_pathhandler_instance()  # resync
        self.config_node.imcoadd.input_images = self.input_images

        self.zpkey = self.config_node.imcoadd.zp_key or ZP_KEY
        # self.ic_keys = IC_KEYS

        # self.define_paths(working_dir=self.config.path.path_processed)

        self.input_headers.check_uniqueness(self._homogeneous_header_keys, self.logger)
        self.center = None if self.plan.coadd_routine == "direct" else self.input_headers.deprojection_center
        self.logger.debug(f"Deprojection center: {self.center}")

        if not get_key(self.config_node.imcoadd, "coadd_image"):
            self.config_node.imcoadd.coadd_image = self.path.imcoadd.coadd_image
        self.config_node.input.coadd_image = self.config_node.imcoadd.coadd_image
        self.logger.debug(f"Coadd Image: {self.config_node.imcoadd.coadd_image}")
        if self.config_node.settings.is_multi_epoch:
            self._guard_coadd_identity()

        self.logger.info(f"Initialization for ImCoadd is completed")

    def _validate_direct_grid(self, tolerance: float = 1e-7) -> None:
        reference_header = self.input_headers[0]
        reference_shape = (
            reference_header.get("NAXIS2"),
            reference_header.get("NAXIS1"),
        )
        reference_wcs = WCS(reference_header).celestial.wcs
        mismatched = []
        for name, header in zip(self.input_headers.names[1:], self.input_headers.headers[1:]):
            shape = (header.get("NAXIS2"), header.get("NAXIS1"))
            same_wcs = reference_wcs.compare(
                WCS(header).celestial.wcs,
                cmp=WCSCOMPARE_ANCILLARY,
                tolerance=tolerance,
            )
            if shape != reference_shape or not same_wcs:
                mismatched.append(name)
        if mismatched:
            raise self._process_error.ValueError(
                f"Direct coaddition requires one matched pixel grid; mismatched inputs: {mismatched[:3]}"
            )
        self.logger.info(f"Validated one shared pixel grid for {len(self.input_images)} inputs")

    def select_input_images(self, nsigma: float = -1.0, metrics=None, extra=None) -> list[str]:
        """Cull multi-epoch inputs by seeing, ellipticity, and depth."""
        # a config predating the key gets the base False at load, never a silent filtering step;
        # multi-epoch configs get 'auto' from the override yml.
        self._selection_meta = {}
        mode = self.config_node.imcoadd.image_selection
        if not (mode and self.config_node.settings.is_multi_epoch):
            return self.input_images

        from ..select.select import (cuts_grammar, metrics_for_paths_from_image_qa, ppflag_mask, resolve_fixed_cuts,
                                     select_from_table, select_images)  # fmt: skip

        plot_path = os.path.join(
            # multi-epoch inputs span nightdates, so figure_dir is a list of dirs;
            # figure_dir is shared by every coadd config of this target
            collapse(self.path.figure_dir, force=True),
            f"{os.path.splitext(get_basename(self.config_node.info.file))[0]}_imcoadd_selection.jpg",
        )
        if get_key(self.config_node.imcoadd, "ppflag_bitmask") is not None:
            # a pre-rename config: its ppflag strings are in the former digit order and are never reinterpreted
            raise ValueError(
                "imcoadd.ppflag_bitmask found: rebuild the imcoadd section (overwrite_config_sections=['imcoadd']) "
                "to get imcoadd.ppflag_allowed before image selection"
            )
        # PPFLAG is a bitmask: the "cut" is an allow-list of bits, not a threshold
        fixed_cuts = {
            "ppflag": ppflag_mask(self.config_node.imcoadd.ppflag_allowed),
            **(get_key(self.config_node.imcoadd, "image_selection_cuts") or {}),
        }

        # Metrics from image_qa when possible: header reads then happen only for the kept
        # frames, in the snapshot. Any failure (unknown column, missing rows would just be
        # NaN, DB down) falls back to reading every header, as before.
        table = None
        default_image_selection_source = "db" if self.config_node.settings.is_pipeline else "headers"
        source = str(
            get_or_set_key(
                self.config_node.imcoadd,
                "image_selection_source",
                default=default_image_selection_source,
            )
        ).lower()
        if source == "db" and len(self.input_images) >= 20 and self.is_connected:
            try:
                numeric_cuts, db_extra = resolve_fixed_cuts(fixed_cuts, metrics, extra, warn=self.logger.warning)
                table, n_found = metrics_for_paths_from_image_qa(self.input_images, metrics=metrics, extra=db_extra)
                self.logger.info(
                    f"Selection metrics from image_qa for {n_found}/{len(self.input_images)} images -- "
                    "may lag the headers if edited out of band; set "
                    "imcoadd.image_selection_source: 'headers' to read headers"
                )
            except ValueError as e:
                self.logger.warning(f"image_qa selection metrics unavailable; reading headers instead: {e}")
                table = None
            except Exception as e:
                if getattr(self, "is_too", False):
                    self.logger.warning(f"image_qa selection metrics unavailable; reading headers instead: {e}")
                else:
                    database_failure(
                        self.logger, f"image_qa selection metrics unavailable; reading headers instead: {e}", e
                    )
                table = None

        if table is not None:
            keep, cuts = select_from_table(
                table, mode=str(mode).lower(), nsigma=nsigma, plot_path=plot_path,
                logger=self.logger, fixed_cuts=numeric_cuts,
            )  # fmt: skip
        else:
            keep, cuts, table = select_images(
                [get_basename(f) for f in self.input_images],
                [fits.getheader(f) for f in self.input_images],
                mode=str(mode).lower(),
                nsigma=nsigma,
                plot_path=plot_path,
                logger=self.logger,
                metrics=metrics,
                extra=extra,
                fixed_cuts=fixed_cuts,
            )
        self._selection_meta = {
            name: (key, table.meta["directions"][name]) for name, key in table.meta.get("keys", {}).items()
        }
        if keep.all():
            return self.input_images
        if not keep.any():
            self.logger.error(f"Quality cuts {cuts} reject all {len(keep)} images",
                              self._process_error.EmptyInputAfterSanityRejection)  # fmt: skip
            raise self._process_error.EmptyInputAfterSanityRejection(
                f"Quality cuts {cuts} reject all {len(keep)} images"
            )

        self.input_images = [f for f, ok in zip(self.input_images, keep) if ok]
        # written back in the operator grammar, so a rerun pins exactly what this run applied
        directions = table.meta.get("directions", {})
        self.config_node.imcoadd.image_selection_cuts = cuts_grammar(cuts, directions)
        return self.input_images

    def _guard_coadd_identity(self):
        """Reject reuse of a coadd built with different settings."""
        coadd_image = collapse(self.config_node.imcoadd.coadd_image, force=True)
        if self.overwrite or not (coadd_image and os.path.exists(coadd_image)):
            return
        header = fits.getheader(coadd_image)
        wanted = self._coadd_provenance()
        if not any(k in header for k in wanted):
            self.logger.warning(
                f"Existing coadd {get_basename(coadd_image)} predates provenance cards; "
                "its settings are unknown and it will be replaced"
            )
            return
        # an absent card records no setting: the product predates it, which is not a conflict
        mismatch = {
            k: (header[k], v)
            for k, (v, _) in wanted.items()
            if k in header and str(header[k]).upper() != str(v).upper()
        }
        if mismatch:
            detail = ", ".join(f"{k}: disk={d!r} config={c!r}" for k, (d, c) in mismatch.items())
            self.logger.error(f"Coadd identity mismatch on {get_basename(coadd_image)}: {detail}")
            raise self._process_error.ValueError(
                f"{get_basename(coadd_image)} exists with different settings ({detail}). "
                "Use config_suffix to keep both products, or overwrite=True to replace it."
            )

    def _prune_factory_scratch(self):
        """Prune idle factory trees for this run's need; an auto scratch still short falls back to the network factory."""
        scratch = self.path.settings.factory_scratch
        wanted = str(get_key(self.config_node.settings, "factory_scratch")).lower() == "auto"
        if not scratch:
            if wanted:
                self.logger.warning(
                    "no local scratch has a budget for this multi-epoch factory; it runs on FACTORY_DIR",
                    self._process_error.ScratchBudgetShortError,
                )
            return
        need = factory_bytes(len(self.input_images)) * 1.1
        cap = float(self.config_node.settings.factory_scratch_cap_gb) * 1e9
        own = os.path.dirname(self.path.imcoadd.factory.manifest_file)
        free = prune_scratch(scratch, need, cap, logger=self.logger, keep=own)
        if wanted and free < need + SCRATCH_RESERVE_GB * 1e9:
            self.logger.warning(
                f"{scratch} has {free/1e9:.0f} GB free after rotation, below the {need/1e9:.0f} GB factory plus reserve; "
                "it runs on FACTORY_DIR",
                self._process_error.ScratchBudgetShortError,
            )
            self.path = self.path.replace(factory_scratch=None)

    def _coadd_provenance(self) -> dict[str, tuple]:
        """Config options that change the coadd, as coadd header cards."""
        node = self.config_node.imcoadd
        shown = lambda value: ("NONE" if value is None or value is False else value)  # noqa: E731
        bp = self.plan
        interp = get_key(node, "interp_type") if bp.interpolate_badpix else None
        cards = {
            "COADDRTN": (shown(get_key(node, "coadd_routine")), "imcoadd.coadd_routine"),
            "COADDMOD": (shown(get_key(node, "coadd_mode")), "imcoadd.coadd_mode"),
            "COADDWGT": (shown(node.coadd_weighting), "imcoadd.coadd_weighting"),
            "BPMPOL":   (shown(bp.badpix_propagation_policy_across_astrometric_reprojection), "imcoadd.badpix_reprojection_policy"),
            "ZBPWGT":   (bool(bp.zero_badpix_coadd_weight), "imcoadd.zero_badpix_coadd_weight"),
            "SATPOL":   (bp.saturation_reprojection_policy, "imcoadd.saturation_reprojection_policy"),
            "ZPSCALE":  (bp.zpscale, "imcoadd.zpscale"),
            "INTERP":   (shown(interp), "imcoadd.interp_type"),
            "CONVOLVE": (shown(bp.convolve), "imcoadd.convolve"),
            "JOINTWCS": (bp.joint_wcs, "imcoadd.joint_wcs"),
            "IMGSELEC": (shown(get_key(node, "image_selection")), "imcoadd.image_selection"),
            "COVPOL":   (bp.coverage_policy.upper(), "imcoadd.coverage_policy"),
            "SATMASK":  (bool(bp.satellite_mask_enabled), "imcoadd.satellite_mask.enabled"),
            "SRCMASK":  (shown(bp.source_mask), "imcoadd.source_mask"),
            "BKGBOX":   (bp.background_box_size, "imcoadd.background.box_size"),
            "BKGFILT":  (bp.background_filter_size, "imcoadd.background.filter_size"),
            "BKGEXCL":  (bp.background_exclude_percentile, "imcoadd.background.exclude_percentile"),
        }  # fmt: skip
        cards["WGTMODEL"] = (self.weight_model(), "single-frame weight model")
        mode = str(get_key(node, "coadd_mode") or "").lower()
        if mode == "clipped":
            cards["CLIPSIG"] = (bp.clip_sigma, "coadd_mode_options.clipped.clip_sigma")
            cards["CLIPAFR"] = (bp.clip_ampfrac, "coadd_mode_options.clipped.clip_ampfrac")
            cards["CLIPTWO"] = (bp.clip_two_sample_fallback, "coadd_mode_options.clipped.two_sample_fallback")
        if mode == "proper":
            cards["PROPWMP"] = (
                self._proper_weight_policy().upper(),
                "coadd_mode_options.proper.weight_map_policy",
            )
        return cards

    def _group_IMCMB(
        self, input_images: list[str], output_images: list[str] = None
    ) -> dict[tuple[str, str, str], list[list[str]]]:
        """Group images by the master frames recorded in IMCMB."""
        # construct zdf bundles for dict keys; cached per instance so the header reads
        # (~80 ms each over NFS) are paid once per run, not once per stage
        cache = self._zdf_cache
        calibs = []
        for image in input_images:
            if image not in cache:
                cache[image] = get_zdf_from_header_IMCMB(image)
            calibs.append(cache[image])

        groups = dict()
        if output_images is not None:
            for input_image, output_image, zdf in zip(input_images, output_images, calibs):
                key = tuple(zdf)
                groups.setdefault(key, [[], []])[0].append(input_image)
                groups[key][1].append(output_image)
        else:
            for input_image, zdf in zip(input_images, calibs):
                key = tuple(zdf)
                groups.setdefault(key, []).append(input_image)

        return groups

    def calculate_weight_map(
        self,
        input_images: list[str] | None = None,
        out_weights: list[str] | None = None,
    ) -> list[str]:
        """Calculate weights from pristine inputs, using input_images only for naming."""
        if input_images is None:
            input_images = get_key(self.config_node.imcoadd, "bkgsub_images") or self.input_images

        value_images = self.input_images  # r_p. input_images for name carrying

        st = time.time()
        # self._use_gpu = False  # all([use_gpu, self.config.imcoadd.gpu, self._use_gpu])
        device_id = "CPU"  # GPU weight path disabled

        self.logger.info(f"Start weight-map calculation")

        factory = self.path.imcoadd.factory
        # SWarp finds these by WEIGHT_SUFFIX, so they must sit beside the images they weight
        out_weights = atleast_1d(out_weights if out_weights is not None else factory.stage_images(input_images, "weight", factory.bkgsub_dir))  # fmt: skip
        self.config_node.imcoadd.bkgsub_weight_images = out_weights

        groups = self._group_IMCMB(value_images, out_weights)
        self.logger.info(f"{len(groups)} groups for weight map calculation.")
        self.logger.debug(f"calculate_weight_map groups: {groups}")

        for i, (
            (z_m_file, d_m_file, f_m_file),
            (group_values, group_outputs),
        ) in enumerate(groups.items()):
            st_loop = time.time()
            self.logger.debug(f"IMCMB group {i}: {z_m_file}, {d_m_file}, {f_m_file}")
            # calibs = get_zdf_from_header_IMCMB(input_images[0])  # trust the grouping and use the first image for calibs
            calibs = [z_m_file, d_m_file, f_m_file]
            self.logger.debug(f"Group {i} calibs: {calibs}")
            d_m_file, f_m_file, sig_z_file, sig_f_file = PathHandler.resolve_weight_map_input_abspath(calibs)

            self.logger.debug(f"{time_diff_in_seconds(st_loop)} seconds for group {i} preparation")

            uncalculated_images = []
            uncalculated_outputs = []

            for vimg, oname in zip(group_values, group_outputs):
                if os.path.exists(oname) and not self.overwrite:
                    if fits.getheader(oname).get("WGTMODEL") == self.weight_model():
                        self.logger.debug(f"Already exists; skip generating {oname}")
                        continue
                uncalculated_images.append(vimg)
                uncalculated_outputs.append(oname)
            if len(uncalculated_images) < len(group_values):
                self.logger.info(
                    f"Group {i + 1}: {len(group_values) - len(uncalculated_images)} existing weight maps "
                    f"skipped, {len(uncalculated_images)} to compute"
                )

            if uncalculated_images:
                st_image = time.time()
                with acquire_available_gpu(device_id=device_id) as acquired:
                    if acquired is None:
                        from .weight import calc_weight_with_cpu

                        calc_weight = calc_weight_with_cpu
                        self.logger.info(f"Calculate weight map with CPU [group {i + 1}/{len(groups)}]")
                        acquired = "CPU"
                        bp = self.plan
                        zero_mask = None
                        fit_mask = None
                        if bp.use_smooth_weight_during_coaddition or (
                            bp.zero_badpix_in_single_weight_map and not bp.interpolate_badpix
                        ):
                            # interpolation off but bad-pixel weights still zeroed
                            mask_file, badpix = self._get_bpmask(uncalculated_images[0])
                            fit_mask = fits.getdata(mask_file) == badpix
                            if bp.zero_badpix_in_single_weight_map and not bp.interpolate_badpix:
                                zero_mask = fit_mask
                        weight_out = (
                            PathHandler.weight_map(uncalculated_images) if self._output_single_weight_maps else None
                        )
                        calc_weight(
                            uncalculated_images,
                            d_m_file,
                            f_m_file,
                            sig_z_file,
                            sig_f_file,
                            out_names=uncalculated_outputs,
                            weight_out=weight_out,
                            zero_mask=zero_mask,
                            source_catalogs=self._source_catalogs(uncalculated_images),
                            fit_mask=fit_mask,
                            logger=self.logger,
                            ivar_out=(
                                PathHandler.ivar_map(uncalculated_images)
                                if bp.dump_unsmoothed_single_weight_map
                                else None
                            ),
                        )
                    else:
                        bp = self.plan
                        if bp.use_smooth_weight_during_coaddition:
                            raise NotImplementedError(
                                "smoothed weight maps are CPU-only (the GPU weight kernel has no smoothing "
                                "pass); set imcoadd.gpu: False"
                            )
                        if bp.zero_badpix_in_single_weight_map and not bp.interpolate_badpix:
                            raise NotImplementedError(
                                "zero_badpix_coadd_weight without interpolation is CPU-only "
                                "(the GPU weight kernel is untrusted anyway); set imcoadd.gpu: False"
                            )
                        if bp.dump_unsmoothed_single_weight_map:
                            raise NotImplementedError(
                                "dump_unsmoothed_single_weight_map is written by the CPU weight path; set imcoadd.gpu: False"
                            )
                        from .weight import calc_weight_with_gpu

                        calc_weight = calc_weight_with_gpu
                        self.logger.info(
                            f"Calculate weight map with GPU device {acquired} [group {i + 1}/{len(groups)}]"
                        )
                        calc_weight(
                            uncalculated_images,
                            d_m_file,
                            f_m_file,
                            sig_z_file,
                            sig_f_file,
                            acquired=acquired,
                            out_names=uncalculated_outputs,
                        )

                self.logger.debug(
                    f"Weight-map calculation (device={device_id}) for group {i} is completed in {time_diff_in_seconds(st_image)} seconds"
                )
            else:
                self.logger.info("All weight images already exist. Skipping weight map calculation")

            self.logger.info(
                f"Weight maps completed for group {i + 1}/{len(groups)} in {time_diff_in_seconds(st_loop)} seconds "
                f"({time_diff_in_seconds(st_loop, return_float=True) / len(group_values):.1f} s/image)"
            )

        return self.config_node.imcoadd.bkgsub_weight_images

    def _bpmask_info(self, image) -> tuple[str, int, str]:
        """Bad-pixel mask file, its bad-pixel value and its BPMID, resolved once per distinct mask."""
        mask_file = PathHandler.get_bpmask(image)
        cached = self._bpmask_cache.get(mask_file)
        if cached is not None:
            return cached
        from ..preprocess.utils import bpmask_id_hdu, ensure_bpmask_image_id

        with fits.open(mask_file, memmap=True) as hdul:
            mask_header = hdul[bpmask_id_hdu(hdul)].header
            badpix = mask_header.get("BADPIX")
            bpmid = str(mask_header.get("IMAGEID") or "").strip()
        if badpix is not None:
            self.logger.debug(f"BADPIX found in header. Using badpix {badpix}.")
        else:
            badpix = 1
            self.logger.warning(
                "BADPIX not found in header. Using default value 1.",
                self._process_error.KeyError,
            )
        if not bpmid:
            bpmid = ensure_bpmask_image_id(mask_file)
            self.logger.info(f"Minted IMAGEID {bpmid} into the legacy bad-pixel mask {get_basename(mask_file)}")
        info = (mask_file, int(badpix), bpmid)
        self._bpmask_cache[mask_file] = info
        return info

    def _get_bpmask(self, image) -> tuple[str, int]:
        mask_file, badpix, _ = self._bpmask_info(image)
        return mask_file, badpix

    def apply_bpmask(
        self,
        input_images: list[str] | None = None,
        weight_images: list[str] | None = None,
    ) -> list[str]:
        if input_images is None:
            input_images = get_key(self.config_node.imcoadd, "bkgsub_images") or self.input_images
        st = time.time()

        device_id = "CPU"  # GPU interpolation disabled

        self.logger.info("Start the interpolation for bad pixels")
        self._record_bpmids()

        factory = self.path.imcoadd.factory
        interp_dir = self.storage.interp_dir
        interp_images = factory.stage_images(input_images, "interp", interp_dir)
        self.config_node.imcoadd.interp_images = interp_images

        # bpmask_array, header = fits.getdata(self.config.preprocess.bpmask_file, header=True)

        method = self.config_node.imcoadd.interp_type
        weight = self.plan.compute_single_weight_maps  # derived: outputs or internal consumers
        # Where this run wrote them, not wherever a sibling of the input happens to sit:
        # reproject-first writes weights to the factory, and a stale one next to the input
        # would be read in silence.
        weight_of = dict(zip(input_images, weight_images)) if weight_images is not None else {}
        zero_interp = self.plan.zero_badpix_in_single_weight_map

        uncalculated_images = []
        calculated_outputs = []
        for input_image_file, output_file in zip(input_images, interp_images):
            if os.path.exists(output_file) and not self.overwrite:
                sidecar = PathHandler.weight_map(output_file)
                if not weight or (
                    os.path.exists(sidecar) and fits.getheader(sidecar).get("WGTMODEL") == self.weight_model()
                ):
                    self.logger.debug(f"Already exists; skip generating {output_file}")
                    continue
            uncalculated_images.append(input_image_file)
            calculated_outputs.append(output_file)

        if 0 < len(uncalculated_images) < len(input_images):
            self.logger.info(
                f"{len(input_images) - len(uncalculated_images)} existing interp products skipped, "
                f"{len(uncalculated_images)} to compute"
            )
        # interpolate
        if not uncalculated_images:
            self.logger.info("No images to interpolate. Skipping")
        else:
            groups = self._group_IMCMB(uncalculated_images, calculated_outputs)
            self.logger.info(f"{len(groups)} groups for bad pixel interpolation.")
            self.logger.debug(f"apply_bpmask groups: {groups}")

            for group_id, ((z, d, f), [input_images, output_images]) in enumerate(groups.items()):
                mask_file, badpix, bpmid = self._bpmask_info(input_images[0])

                with acquire_available_gpu(device_id=device_id) as acquired:
                    if acquired is None:
                        from .interpolate import interpolate_masked_pixels_cpu

                        interpolate_masked_pixels = interpolate_masked_pixels_cpu
                        self.logger.info(f"Interpolate masked pixels with CPU [group {group_id + 1}/{len(groups)}]")
                    else:
                        from .interpolate import interpolate_masked_pixels_subprocess

                        interpolate_masked_pixels = interpolate_masked_pixels_subprocess
                        self.logger.info(
                            f"Interpolate masked pixels with GPU device {acquired} [group {group_id + 1}/{len(groups)}]"
                        )

                    group_weights = [weight_of[f] for f in input_images] if weight_of else weight
                    st_group = time.time()
                    try:
                        interpolate_masked_pixels(
                            input_images,
                            mask_file,
                            output_images,
                            method=method,
                            badpix=badpix,
                            weight=group_weights,
                            zero_interp_weight=zero_interp,
                            device=acquired,
                            bpmid=bpmid,
                            **({"logger": self.logger} if acquired is None else {}),
                        )
                    except Exception as e:
                        # The GPU subprocess fails for reasons that have nothing to do with
                        # the data — a cupy/CUDA toolkit mismatch is the usual one — and the
                        # numba kernel next door gives the same answer. Preprocess already
                        # falls back this way; imcoadd used to let it kill the whole coadd.
                        if acquired is None:
                            raise
                        from .interpolate import interpolate_masked_pixels_cpu

                        self.logger.warning(f"GPU interpolation failed, falling back to CPU: {e}")
                        interpolate_masked_pixels_cpu(
                            input_images,
                            mask_file,
                            output_images,
                            method=method,
                            badpix=badpix,
                            weight=group_weights,
                            zero_interp_weight=zero_interp,
                            device=None,
                            logger=self.logger,
                            bpmid=bpmid,
                        )
                self.logger.info(
                    f"Interpolation completed for group {group_id + 1}/{len(groups)} in "
                    f"{time_diff_in_seconds(st_group)} seconds "
                    f"({time_diff_in_seconds(st_group, return_float=True) / len(input_images):.1f} s/image)"
                )

            self.logger.info(
                f"Interpolation for bad pixels is completed in {time_diff_in_seconds(st)} seconds "
                f"({time_diff_in_seconds(st, return_float=True)/len(input_images):.1f} s/image)"
            )

        self.images_to_coadd = interp_images
        return interp_images

    def zpscale(self, input_images: list[str] | None = None, write_headers: bool = True) -> list[str]:
        """Stamp or scrub FLXSCALE in the snapshot and optional file headers."""
        if input_images is None:
            input_images = self.images_to_coadd
        if not self.plan.zpscale:
            # Nothing scales the pixels (combine gets flxscales=False, SWarp gets
            # -FSCALE_KEYWORD NOFSCALE), so the snapshot must not carry a factor either.
            for hdr in self.input_headers:
                hdr.pop("FLXSCALE", None)  # stale photometry-era cards must not aggregate
            self.logger.debug("zpscale off; stale FLXSCALE scrubbed from the snapshot")
            return input_images
        st = time.time()
        zpvalues = self.input_headers.values(self.zpkey)
        for i, zp in enumerate(zpvalues):
            if zp is None:
                msg = f"{self.zpkey} is None for {input_images[i]}"
                self.logger.error(msg, self._process_error.PreviousStageError)
                raise self._process_error.PreviousStageError(msg)
        # base zero point for flux scaling
        # base = np.where(zpvalues == np.max(zpvalues))[0][0]
        # self.zp_base = zpvalues[base]
        # if self.zp_base < np.max(zpvalues):
        #     self.logger.warning(
        #         f"Scaline downward: destination ZP: ({self.zp_base}), "
        #         f"max image ZP: ({np.max(zpvalues)})"
        #     )
        self.logger.debug(f"Reference zero point: {self.zp_base}")
        for i, (file, zp) in enumerate(zip(input_images, zpvalues)):
            flxscale = 10 ** (0.4 * (self.zp_base - zp))
            if write_headers:
                with fits.open(file, mode="update") as hdul:
                    hdul[0].header["FLXSCALE"] = (
                        flxscale,
                        "flux scaling factor by 7DT Pipeline (ImCoadd)",
                    )
                    hdul.flush()
            # Stamp on snapshot so coadd_header (SATURATE/EGAIN) can read it back without fits I/O
            self.input_headers[i]["FLXSCALE"] = (
                flxscale,
                "flux scaling factor by 7DT Pipeline (ImCoadd)",
            )
            self.logger.debug(f"{get_basename(file)} FLXSCALE: {flxscale:.3f}")

        self.logger.info(f"ZP scaling is completed in {time_diff_in_seconds(st)} seconds")
        return input_images

        # ------------------------------------------------------------
        # \tZP Scale
        # ------------------------------------------------------------
        # self.path_scaled = f"{path_output}/scaled"
        # os.makedirs(self.path_scaled, exist_ok=True)

        # self.logger.debug(f"Flux Scale to ZP={self.zp_base}")
        # zpscaled_images = []
        # _st = time.time()
        # for ii, (inim, _zp) in enumerate(
        #     zip(self.config.imcoadd.bkgsub_files, self.zpvalues)
        # ):
        #     self.logger.debug(f"[{ii:>6}] {get_basename(inim)}")
        #     _fscaled_image = f"{self.path_scaled}/{get_basename(inim).replace('fits', 'zpscaled.fits')}"
        #     if not os.path.exists(_fscaled_image):
        #         with fits.open(inim, memmap=True) as hdul:
        #             _data = hdul[0].data
        #             _hdr = hdul[0].header
        #             _fscale = 10 ** (0.4 * (self.zp_base - _zp))
        #             _fscaled_data = _data * _fscale
        #             self.logger.debug(
        #                 f"x {_fscale:.3f}",
        #             )
        #             fits.writeto(_fscaled_image, _fscaled_data, _hdr, overwrite=True)
        #     zpscaled_images.append(_fscaled_image)
        # self.zpscaled_images = zpscaled_images
        # _delt = time.time() - _st
        # self.logger.debug(f"--> Done ({_delt:.1f}sec)")

    def prepare_convolution(self, input_images: list[str] | None = None, weight: bool = False):
        """Prepare seeing-match kernels and output paths."""
        if input_images is None:
            input_images = self.images_to_coadd

        method = self.plan.convolve.lower()
        self.conv_method = method
        self.logger.info(f"Prepare the convolution with {method} method")

        self._conv_inputs = input_images
        self.kernels = []

        if method == "gaussian":
            from ..utils import force_symlink

            factory = self.path.imcoadd.factory
            conv_dir = self.storage.conv_dir
            self.config_node.imcoadd.conv_files = factory.stage_images(input_images, "conv", conv_dir)

            # Get peeings for convolution. Read them off the snapshot, not the files:
            # under reproject-first these inputs are SWarp resamp products, and PEEING is
            # not in the swarp COPY_KEYWORDS list. The pixel scale is unchanged by the
            # resampling, so the singles' PEEING is still the right value.
            peeings = self.input_headers.values("PEEING")
            if len(peeings) != len(input_images):
                peeings = [None] * len(input_images)
            peeings = [p if p is not None else fits.getheader(f).get("PEEING") for f, p in zip(input_images, peeings)]
            if any(p is None for p in peeings):
                missing = [get_basename(f) for f, p in zip(input_images, peeings) if p is None]
                self.logger.error(
                    f"No PEEING for {missing[:3]}; cannot match seeing",
                    self._process_error.KeyError,
                )
                raise self._process_error.KeyError(f"No PEEING for {len(missing)} input(s); cannot match seeing")

            # max_peeing = np.max(peeings)
            max_peeing = float(np.max(peeings))
            target_seeing = get_key(self.config_node.imcoadd, "target_seeing")
            if isinstance(target_seeing, (int, float)) and not isinstance(target_seeing, bool):
                target_peeing = target_seeing / collapse(self.path.pixscale, raise_error=True)
                if target_peeing < max_peeing:
                    # convolving *down* is not possible; the yml documents this fallback
                    self.logger.warning(
                        f"target_seeing {target_seeing} is below the worst input seeing "
                        f"({max_peeing * collapse(self.path.pixscale, raise_error=True):.3f}); using that instead"
                    )
                    target_peeing = max_peeing
                self._max_peeing = target_peeing
            else:
                self._max_peeing = max_peeing
            delta_peeings = [self._calc_delta_peeing(peeing) for peeing in peeings]
            self.delta_peeings = delta_peeings
            self.logger.debug(f"PEEINGs: {peeings}")

            for i, delta_peeing in enumerate(delta_peeings):
                if input_images[i] in self._joint_wcs_head_of:  # the joint WCS follows the frame SWarp will read
                    self._joint_wcs_head_of[self.config_node.imcoadd.conv_files[i]] = self._joint_wcs_head_of[
                        input_images[i]
                    ]
                if delta_peeing is None:
                    force_symlink(input_images[i], self.config_node.imcoadd.conv_files[i])
                    if weight and self.plan.compute_single_weight_maps:
                        # Only when the weights genuinely travel with the conv files, i.e.
                        # when `run_convolution(weight=True)` writes the other half of the
                        # set for the frames that ARE convolved. Unconditionally it built
                        # a half-set -- a companion for the frames needing no convolution
                        # and none for the rest -- which no consumer can use, and in
                        # reproject-first nothing reads these at all (the combine takes
                        # its weights from the wht pass via `resampled_images`).
                        force_symlink(
                            self._resolve_weight_companion(input_images[i]),
                            PathHandler.weight_map(self.config_node.imcoadd.conv_files[i]),
                        )
                    self.kernels.append(None)
                else:
                    self.kernels.append(delta_peeing)  # 8*sig + 1 sized

        else:
            self.logger.info("Undefined convolution method. Skipping seeing match")

    def run_convolution(
        self,
        input_images: list[str] | None = None,
        weight=False,
    ) -> list[str]:
        if input_images is None:
            input_images = self._conv_inputs or self.images_to_coadd
        st = time.time()
        method = self.conv_method
        device_id = "CPU"  # GPU convolution disabled

        # from .convolve import convolve_fft, get_edge_mask

        kernels = [k for k in self.kernels if k is not None]
        image_list = [f for f, k in zip(input_images, self.kernels) if k is not None]
        outim_list = [f for f, k in zip(self.config_node.imcoadd.conv_files, self.kernels) if k is not None]
        delta_peeing_list = [v for v, k in zip(self.delta_peeings, self.kernels) if k is not None]

        if not image_list:
            # A single frame or an equal-seeing group needs no convolution.
            conv_files = self.config_node.imcoadd.conv_files
            self.logger.info("Every input already matches the target seeing; nothing to convolve")
            self.images_to_coadd = conv_files
            return conv_files

        with acquire_available_gpu(device_id=device_id) as acquired:

            if acquired is None:
                from .convolve import convolve_fft_cpu

                convolve_fft = convolve_fft_cpu
                self.logger.info(f"Convolution with CPU")
            else:

                from .convolve import convolve_fft_subprocess

                convolve_fft = convolve_fft_subprocess
                self.logger.info(f"Convolution with GPU device {acquired}")

            output = convolve_fft(
                image_list,
                outim_list,
                kernels=kernels,
                device=acquired,
                apply_edge_mask=weight,
                method=method,
                delta_peeing=delta_peeing_list,
            )

            if weight:
                # resolve the inputs' companions (naming differs between stage products and
                # SWarp resamp outputs); the outputs are named to match what
                # prepare_convolution symlinks for the frames it skips
                weight_list = [self._resolve_weight_companion(f) for f, k in zip(input_images, self.kernels) if k is not None]  # fmt: skip
                outwim_list = [PathHandler.weight_map(f) for f, k in zip(self.config_node.imcoadd.conv_files, self.kernels) if k is not None]  # fmt: skip
                self.logger.debug(f"weight_list {weight_list}")
                self.logger.debug(f"outwim_list {outwim_list}")

                if not all([os.path.exists(f) for f in atleast_1d(weight_list)]):
                    self.logger.error(
                        f"Weight map not found for all images.",
                        self._process_error.FileNotFoundError,
                    )
                    raise self._process_error.FileNotFoundError(f"Weight map not found for all images.")

                convolve_fft(
                    weight_list,
                    outwim_list,
                    kernels=kernels,
                    device=acquired,
                    apply_edge_mask=weight,
                    method=method,
                    delta_peeing=delta_peeing_list,
                )

        self.logger.info(
            f"Convolution is completed in {time_diff_in_seconds(st)} seconds ({time_diff_in_seconds(st, return_float=True)/len(input_images):.1f} s/image)"
        )

        conv_files = self.config_node.imcoadd.conv_files
        self.images_to_coadd = conv_files
        return conv_files

    def _resolve_weight_companion(self, image: str) -> str:
        """Resolve an image's valid weight companion under either naming convention."""
        factory = self.path.imcoadd.factory
        candidates = []
        if os.path.dirname(image) == factory.swarp_resample_dir("sci") and not self.plan.resample_weight_in_sci_pass:
            candidates.append(
                collapse(
                    factory.resampled_weight_images([image], pass_type="wht"),
                    force=True,
                )
            )
        candidates += [PathHandler.weight_map(image), swap_ext(image, "weight.fits")]
        for candidate in candidates:
            if candidate and os.path.exists(candidate):
                return candidate
        self.logger.error(
            f"No weight map found for {get_basename(image)}",
            self._process_error.FileNotFoundError,
        )
        raise self._process_error.FileNotFoundError(f"No weight map found for {image}")

    def _calc_delta_peeing(self, peeing):
        # clamped: a target below the worst input is already corrected upstream, this
        # only absorbs float noise on the frame that defines the maximum
        delta_peeing = np.sqrt(max(self._max_peeing**2 - peeing**2, 0.0))
        if delta_peeing == 0:
            self.logger.debug(f"Skipping calculating delta peeing.")
            return None
        else:
            return delta_peeing

    def register_coadd_qa(self):
        """image_qa row, its dependency rows, and the header-derived QA update for the coadd."""
        if not self.is_connected:
            return

        coadd_image = self.config_node.imcoadd.coadd_image
        if not (coadd_image and os.path.exists(coadd_image)):
            self.logger.warning(f"No coadd image to register in image_qa: {coadd_image}")
            return

        if self.process_status_id is not None:
            self.qa_id = self.create_image_qa_data(coadd_image, process_status_id=self.process_status_id)
            self.create_image_qa_dependencies(coadd_image, self.qa_id)

        if self.qa_id is not None:
            qa_data = ImageQATable.from_file(
                coadd_image,
                process_status_id=self.process_status_id,
            )
            self.image_qa.update_data(self.qa_id, **qa_data.to_dict())

        if self._measure_empirical_egain and self.image_qa is not None:
            for single, header in zip(self.input_images, self.input_headers.headers):
                name = os.path.basename(single).replace(".fits", "")
                try:
                    single_qa_id = self.image_qa.read_data_by_params(image_name=name)
                    if single_qa_id is not None:
                        gain, sd = header.get("EGAINEMP"), header.get("EGAINSD")
                        self.image_qa.update_data(
                            single_qa_id,
                            egainemp="None" if gain is None else gain,
                            egainsd="None" if sd is None else sd,
                        )
                except Exception as e:
                    database_failure(self.logger, f"Failed to mirror EGAINEMP of {name} into image_qa: {e}", e)

        self.sync_config_dependencies()

    def _intended_coverage(self, shape):
        """Where this coadd was supposed to carry a value, by the coverage policy's own test on NGEOM."""
        geometric = self._coadd_counts.geometric
        if geometric is None or tuple(geometric.shape) != tuple(shape):
            from scipy.ndimage import binary_fill_holes

            self.logger.debug("No NGEOM plane; the coadd's coverage is taken from the finite region's topology")
            return None, binary_fill_holes
        n_inputs = len(atleast_1d(self.input_images))
        keep = geometric == n_inputs if self.plan.coverage_policy == "intersection" else geometric > 0
        return keep, None

    def fill_coadd_nan(self) -> int:
        """Fill holes inside the coadd's coverage and zero what lies outside it, so the image carries no NaN.

        The weight and the count planes are deliberately left alone: they still record that those pixels
        carried no information. Only the science image is made NaN-free, for readers that cannot take one."""
        if not self.plan.fill_nan:
            return 0
        st = time.time()
        coadd_image = collapse(self.config_node.imcoadd.coadd_image, force=True)
        data, header = fits.getdata(coadd_image, header=True, memmap=False)
        holes = ~np.isfinite(data)
        if not holes.any():
            return 0
        keep, topology = self._intended_coverage(data.shape)
        keep = topology(~holes) if keep is None else keep
        interior, outside = holes & keep, holes & ~keep
        n_interior, n_outside = int(interior.sum()), int(outside.sum())
        if not (keep & ~holes).any():
            raise self._process_error.ValueError(
                f"Coadd has no finite pixel inside its intended coverage ({n_interior} hole pixels, nothing to fill "
                f"from): {coadd_image}"
            )
        method = False
        if n_interior:
            try:
                import maskfill  # noqa: F401  presence check only; fill_masked_tiles does the work
            except ImportError as e:
                # a cosmetic fill is not worth failing a finished coadd for; say so and leave the holes
                self.logger.warning(f"maskfill unavailable ({e}); {n_interior} interior NaN pixels are kept")
                n_interior = 0
            else:
                # tile by tile, never the whole grid: maskfill reallocates and reconvolves everything it is
                # handed, once per pixel of hole depth, which cost 68 s for 1818 pixels on a 10200x6800 coadd
                tiles, n_interior = fill_masked_tiles(data, holes, interior, logger=self.logger)
                method = "MASKFILL"
                self.logger.debug(f"NaN fill: {n_interior} pixels over {tiles} tiles")
        data[outside] = 0.0
        header["NANFILL"] = (method, "Interior holes filled (maskfill, van Dokkum & Pasha)")
        header["NNANFILL"] = (n_interior, "Interior hole pixels filled")
        header["NNANEDGE"] = (n_outside, "Pixels outside the coadd coverage, set to 0")
        fits.writeto(coadd_image, data, header=header, overwrite=True)
        self.logger.info(
            f"NaN fill: {n_interior} interior hole pixels filled, {n_outside} outside the coverage zeroed "
            f"in {time_diff_in_seconds(st)} seconds"
        )
        return n_interior

    def plot_coadd_image(self):
        coadd_img = self.config_node.imcoadd.coadd_image
        basename = os.path.basename(coadd_img)
        path_to_plot = os.path.join(collapse(self.path.figure_dir, force=True), swap_ext(basename, "jpg"))
        data, header = fits.getdata(coadd_img, header=True, memmap=False)
        # same orientation as the check plots, so this and <coadd>_counts.jpg blink against each other
        save_fits_as_figures(orient_for_raster(data, display_flips(header)), path_to_plot, overwrite=True)
        self.logger.info(f"Coadd image is plotted and saved in {path_to_plot}.")

    def _update_header(self):
        """Legacy routine: overlay ``self.input_headers.coadd_header`` onto the SWarp-written coadd FITS."""
        coadd_header = self.input_headers.coadd_header
        with fits.open(self.config_node.imcoadd.coadd_image, mode="update") as hdul:
            header = hdul[0].header
            for card in coadd_header.cards:
                header[card.keyword] = (card.value, card.comment)
            hdul.flush()
