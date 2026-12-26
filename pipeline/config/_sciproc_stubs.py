# AUTO-GENERATED — do not edit manually.
# Source: sciproc_base.yml
# Run update_config_artifacts() to regenerate.
from __future__ import annotations
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from pipeline.config.base import ConfigNode

    class FlagNode(ConfigNode):
        astrometry: bool
        single_photometry: bool
        coadd: bool
        coadd_photometry: bool
        subtraction: bool
        difference_photometry: bool

    class InfoNode(ConfigNode):
        file: Any
        project: str
        creation_version: Any
        runtime_version: Any
        creation_datetime: Any
        last_update_datetime: Any

    class SettingsNode(ConfigNode):
        is_too: bool
        is_pipeline: bool
        is_multi_epoch: bool
        obsmode: Any
        coadd: bool
        sanity_from_db: bool
        factory_scratch: Any
        factory_scratch_cap_gb: int
        factory_autoclean: Any
        gpu_enabled: bool
        verbose_gpu: bool
        last_run_kwargs: Any

    class LoggingNode(ConfigNode):
        level: str
        file: Any
        format: str
        handlers: list

    class InputNode(ConfigNode):
        calibrated_images: Any
        processed_dir: Any
        coadd_image: Any
        difference_image: Any

    class AstrometryNode(ConfigNode):
        input_images: Any
        runtime_version: Any
        eval_match_radius: float
        path: dict
        ahead_file: Any
        local_astref: Any
        scamp_timeout: str
        solvefield_timeout: int
        satellite_mask: dict

    class SinglePhotometryNode(ConfigNode):
        input_images: Any
        runtime_version: Any
        use_weight_map: bool
        backphoto: str
        ref_cat: Any
        flagcut: int
        check: bool
        filters_to_check: Any
        filter_check: dict
        satur_margin: float
        satellite_mask: dict

    class ImcoaddNode(ConfigNode):
        input_images: Any
        runtime_version: Any
        coadd_routine: str
        coadd_mode: str
        coadd_weighting: str
        coadd_mode_options: dict
        coverage_policy: str
        match_swarp_size: bool
        deprojection_center: Any
        image_selection: bool
        image_selection_cuts: Any
        image_selection_source: Any
        ppflag_allowed: str
        coadd_image: Any
        coadd_mask_image: Any
        coadd_counts_image: Any
        gpu: bool
        device: int
        zp_key: str
        zpscale: bool
        bkgsub_type: str
        background: dict
        source_mask: bool
        manual_source_mask: Any
        dump_source_masks: bool
        output_weight_map: bool
        output_single_weight_maps: bool
        output_footprint: bool
        output_mask_map: bool
        output_counts_map: bool
        output_egain_map: bool
        empirical_egain: dict
        fill_nan: bool
        dump_reprojected_masks: bool
        satellite_mask: dict
        output_sky_rms_map: bool
        output_bkg_map: bool
        joint_wcs: bool
        joint_wcs_catalog: str
        interpolate_badpix: bool
        interp_type: str
        zero_badpix_coadd_weight: bool
        badpix_reprojection_policy: str
        saturation_reprojection_policy: str
        dump_unreprojected_interp: bool
        dump_unreprojected_weight: bool
        dump_unsmoothed_single_weight_map: bool
        intermediate_policy: str
        memory_image_limit: int
        dump_bkgsub: bool
        lean_factory: bool
        coadd_scratch: str
        swarp_options_override: Any
        convolve: Any
        target_seeing: Any

    class CoaddPhotometryNode(ConfigNode):
        input_images: Any
        runtime_version: Any
        use_weight_map: bool
        backphoto: str
        ref_cat: Any
        flagcut: int
        check: bool
        filters_to_check: Any
        filter_check: dict
        satur_margin: float
        satellite_mask: dict

    class ImsubtractNode(ConfigNode):
        input_image: Any
        runtime_version: Any
        reference_image: Any

    class DifferencePhotometryNode(ConfigNode):
        input_images: Any
        runtime_version: Any
        use_weight_map: bool
        ref_cat: Any
        flagcut: int
        check: bool
        filters_to_check: Any
        filter_check: dict
        satur_margin: float
        satellite_mask: dict

    class SciProcNode(ConfigNode):
        name: Any
        process_id: Any
        sanity: Any
        flag: FlagNode
        info: InfoNode
        settings: SettingsNode
        logging: LoggingNode
        input: InputNode
        astrometry: AstrometryNode
        single_photometry: SinglePhotometryNode
        imcoadd: ImcoaddNode
        coadd_photometry: CoaddPhotometryNode
        imsubtract: ImsubtractNode
        difference_photometry: DifferencePhotometryNode
