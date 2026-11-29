import os
import time
import numpy as np
from pathlib import Path
from glob import glob
from astropy.io import fits
from astropy.table import Table
from datetime import datetime, timedelta

from .. import external
from ..const.sciproc import SCIPROCESS_REGISTRY, SUBTRACTION_SPEC
from ..utils import swap_ext, collapse, time_diff_in_seconds, atleast_1d
from ..tools.table import match_two_catalogs
from ..config.utils import get_key
from ..errors import SubtractionError
from ..path.path import PathHandler
from ..preprocess.plotting import save_fits_as_figures
from ..tools.ds9 import create_ds9_region_file

from ..services.setup import BaseSetup
from ..services.database.handler import DatabaseHandler
from ..services.database.image_qa import ImageQATable
from ..services.checker import Checker
from ..services.database.query import RawImageQuery
from ..services.version_check import RuntimeVersionMixin

from .utils import select_sources
from ..io.ldac import read_catalog


class ImSubtract(BaseSetup, DatabaseHandler, Checker, RuntimeVersionMixin):
    _process_spec = SUBTRACTION_SPEC

    def __init__(
        self,
        config=None,
        logger=None,
        queue=None,
    ) -> None:

        super().__init__(config, logger, queue)
        self.logger.process_error = SubtractionError
        self.name = self.config_node.name
        self.reference_images = None

        self.qa_id = None
        self.is_too = self.config_node.settings.is_too
        DatabaseHandler.__init__(self, use_database=self.config_node.settings.is_pipeline, is_too=self.is_too)

        if self.is_connected:
            self.process_status_id = self.create_process_data(self.config_node)
            self.reset_exceptions("subtraction")

            if self.process_status_id is not None:
                from ..services.database.handler import ExceptionHandler

                self.logger.database = ExceptionHandler(self.process_status_id)

            if self.too_id is not None:
                self.logger.debug(f"Initialized DatabaseHandler for ToO data management, ToO ID: {self.too_id}")
            else:
                self.logger.debug(
                    f"Initialized DatabaseHandler for pipeline and QA data management, Pipeline ID: {self.process_status_id}"
                )
            self.update_progress(SCIPROCESS_REGISTRY.configured_progress("subtraction"), "imsubtract-configured")

    @classmethod
    def from_list(cls, input_images):
        from ..config import SciProcConfiguration

        image_list = []
        for image in input_images:
            path = Path(image)
            if not path.is_file():
                print(f"{image} does not exist or is not a file.")
                return None
            image_list.append(path.parts[-1])  # str

        working_dir = str(path.parent.absolute())

        config = SciProcConfiguration.user_config(working_dir=working_dir)
        config.input.calibrated_images = image_list
        return cls(config=config)

    @property
    def sequential_task(self):
        """[(number, name, use_gpu), ...]"""
        return [(1, "run", False)]

    def run(self, overwrite=False):
        overwrite = self.resolve_overwrite(overwrite)
        st = time.time()
        self.logger.info(f"Start 'ImSubtract'")
        try:
            self.find_reference_image()
            if self.reference_images is None:  # if not found, do not run
                self.logger.info(f"No reference image found for {self.name}; Skipping transient search.")
                self.logger.info(f"'ImSubtract' is Completed in {time_diff_in_seconds(st)} seconds")
                self.update_progress(SCIPROCESS_REGISTRY.completed_progress("subtraction"), "imsubtract-completed")
                return

            self.define_paths(overwrite)
            self.update_progress(
                SCIPROCESS_REGISTRY.milestone_progress("subtraction", "define_paths"),
                "imsubtract-define-paths-completed",
            )

            if not overwrite and os.path.exists(self.subt_image_file):
                self.logger.info(f"Subtracted image already exists: {self.subt_image_file}; Skipping subtraction.")
                self.logger.info(f"'ImSubtract' is Completed in {time_diff_in_seconds(st)} seconds")
                self.update_progress(SCIPROCESS_REGISTRY.completed_progress("subtraction"), "imsubtract-completed")
                self.config_node.flag.subtraction = True
                return

            self.create_substamps()
            self.update_progress(
                SCIPROCESS_REGISTRY.milestone_progress("subtraction", "create_substamps"),
                "imsubtract-create-substamps-completed",
            )

            self.create_masks()
            self.update_progress(
                SCIPROCESS_REGISTRY.milestone_progress("subtraction", "create_masks"),
                "imsubtract-create-masks-completed",
            )

            self.run_hotpants()
            self.update_progress(
                SCIPROCESS_REGISTRY.milestone_progress("subtraction", "run_hotpants"),
                "imsubtract-run-hotpants-completed",
            )

            self.mask_unsubtracted()

            self.update_header(add_version=True)

            self.plot_subtracted_image()

            # Create QA data for subtracted image if database is connected
            if self.is_connected and self.process_status_id is not None:
                subt_image = self.subt_image_file
                if subt_image and os.path.exists(subt_image):
                    self.qa_id = self.create_image_qa_data(subt_image, process_status_id=self.process_status_id)
                    self.create_image_qa_dependencies(subt_image, self.qa_id)

            # Update QA data from header if database is connected
            if self.is_connected and self.qa_id is not None:
                subt_image = self.subt_image_file
                if subt_image and os.path.exists(subt_image):
                    qa_data = ImageQATable.from_file(
                        subt_image,
                        process_status_id=self.process_status_id,
                    )
                    self.image_qa.update_data(self.qa_id, **qa_data.to_dict())

            self.sync_config_dependencies()

            self.update_progress(SCIPROCESS_REGISTRY.completed_progress("subtraction"), "imsubtract-completed")

            self.config_node.flag.subtraction = True
            self.record_runtime_version()
            self.logger.info(f"'ImSubtract' is Completed in {time_diff_in_seconds(st)} seconds")

        except Exception as e:
            self.logger.error(
                f"Error during imsubtract processing: {str(e)}",
                SubtractionError.UnknownError,
                exc_info=True,
            )
            raise

    def find_reference_image(self, use_db: bool = True):

        obs, filt, date = self.path.name.obj[0], self.path.name.filter[0], self.path.name.date[0]
        image_list = RawImageQuery().for_target(obs).with_filter(filt).fetch()["sci"]

        self.logger.debug(f"Image list: {len(image_list)} images")
        available_dates = list(set([img["obstime"].date().strftime("%Y%m%d") for img in image_list]))
        self.logger.debug(f"Full dates: {available_dates}")

        if date in available_dates:
            available_dates.remove(date)

        if available_dates:
            self.logger.debug(f"Available dates: {available_dates}")
            # Convert input date to datetime
            input_date = datetime.strptime(date, "%Y%m%d")

            # Find the date that is farthest from the input date
            farthest_date = max(available_dates, key=lambda d: abs((datetime.strptime(d, "%Y%m%d") - input_date).days))
            farthest_date_dt = datetime.strptime(farthest_date, "%Y%m%d")

            # Check farthest date and +/- 5 day
            search_dates = []
            for i in range(6):
                search_dates.append(farthest_date_dt + timedelta(days=i - 3))

            # Search in both processed and too directories
            base_paths = ["/lyman/data2/processed", "/lyman/data2/too"]

            for search_date in search_dates:
                date_formatted = search_date.strftime("%Y-%m-%d")

                if date_formatted == datetime.strptime(date, "%Y%m%d").strftime("%Y-%m-%d"):
                    continue

                for base_path in base_paths:
                    ref_pattern = f"{base_path}/{date_formatted}/{obs}/{filt}/coadd/*coadd.fits"

                    ref_images = glob(ref_pattern)

                    if ref_images:
                        self.reference_images = ref_images
                        self.logger.info(f"Reference image found: {self.reference_images}")
                        return

            self.logger.warning(
                f"The reference images are likely to exist but they have not been processed yet. Check observation dates: {available_dates} for {obs}/{filt}",
                SubtractionError.ReferenceImageNotFoundError,
            )

    def define_paths(self, overwrite=False):
        # always consider a single coadd image as input, not a list of images
        local_input_images = atleast_1d(get_key(self.config_node, "imsubtract.input_image"))
        # set from the common input if not set locally

        if any(i is None for i in local_input_images) or len(local_input_images) == 0:
            self.input_images = [self.config_node.input.coadd_image]
        else:
            self.input_images = local_input_images

        # Resolve relative paths against config file directory (not CWD)
        base_dir = os.path.dirname(get_key(self.config_node.info, "file", ""))
        if base_dir:
            resolved = []
            for p in self.input_images:
                p_str = os.fspath(p)
                resolved.append(p_str if os.path.isabs(p_str) else os.path.join(base_dir, p_str))
            self.input_images = resolved

        self.apply_sanity_filter_and_report(current_process=SUBTRACTION_SPEC, overwrite=overwrite)
        input_image = collapse(self.input_images, raise_error=True)
        self.config_node.imsubtract.input_image = input_image

        self.logger.debug(f"ImSubtract inim: {input_image}")

        self.sci_image_file = input_image  # self.path.imcoadd.coadd_image
        # self.sci_source_table_file = get_derived_product_path(self.sci_image_file)
        # self.sci_source_table_file = add_suffix(self.sci_image_file, "cat")

        path_imsub = self.path.replace(input=self.sci_image_file)
        self.sci_source_table_file = path_imsub.catalog

        self.ref_image_file = self.config_node.imsubtract.reference_image or self.reference_images[0]
        self.config_node.imsubtract.reference_image = self.ref_image_file  # sync

        from ..preprocess.utils import get_image_id

        # stamping one here would modify a file the pipeline does not own
        if not get_image_id(self.ref_image_file):
            raise self.logger.process_error.PrerequisiteNotMetError(
                f"Reference image carries no IMAGEID: {self.ref_image_file}."
                " Add one to the file before registering it as a reference;"
                " the pipeline does not modify reference images."
            )
        self.ref_source_table_file = self.ref_image_file.replace(".fits", "_cat.fits")
        # self.ref_source_table_file = swap_ext(self.ref_image_file, "phot.cat")

        # self.ref_source_table_file = swap_ext(self.ref_image_file, "phot.cat")

        # self.subt_image_file = get_derived_product_path(self.sci_image_file, "transient", "subt.fits")
        self.subt_image_file = path_imsub.imsubtract.diffim
        self.config_node.input.difference_image = self.subt_image_file
        self.logger.debug(f"subt_image_file: {self.subt_image_file}")
        self.logger.debug(f"config.input.difference_image: {self.config_node.input.difference_image}")
        # transient_dir = os.path.dirname(self.subt_image_file)
        # if not os.path.exists(transient_dir):
        #     os.makedirs(transient_dir)

        self.path_tmp = self.path.imsubtract.tmp_dir
        self.substamp_file = swap_ext(self.subt_image_file, "ssf.txt")
        self.savexy_file = swap_ext(self.subt_image_file, "xy")
        self.ds9_file = swap_ext(self.subt_image_file, "ssf.reg")

    def create_substamps(self, ds9_region=True):
        sci_source_table = read_catalog(self.sci_source_table_file)
        ref_source_table = read_catalog(self.ref_source_table_file)
        # ref_source_table = Table.read(self.ref_source_table_file, format="ascii")

        # Select substamp sources
        selected_sci_table = select_sources(sci_source_table)
        self.logger.info(
            f"{len(selected_sci_table)} sources are selected out of {len(sci_source_table)} science catalog sources"
        )

        # Match two catalogs
        matched_source_table = match_two_catalogs(selected_sci_table, ref_source_table)
        self.logger.info(
            f"{len(matched_source_table)} sources are matched out of science ({len(selected_sci_table)}) and reference ({len(ref_source_table)}) catalog sources"
        )

        # Write substamp file
        f = open(self.substamp_file, "w")
        for x, y in zip(matched_source_table["X_IMAGE"], matched_source_table["Y_IMAGE"]):
            f.write(f"{x} {y}\n")
        f.close()

        # Create DS9 region file for substamp sources
        if ds9_region:
            create_ds9_region_file(
                matched_source_table["ALPHA_J2000"],
                matched_source_table["DELTA_J2000"],
                filename=self.ds9_file,
            )

    def create_masks(self):
        """FOV masks"""
        self.logger.info(f"Creating masks")
        # Create mask for science image

        # weight_file = swap_ext(self.sci_image_file, "weight.fits")
        path_imsub = self.path.replace(input=self.sci_image_file)
        weight_file = path_imsub.weight

        sci_mask = self._create_mask(
            self.sci_image_file
        )  # weight_file if os.path.exists(weight_file) else self.sci_image_file)
        sci_mask_flatten = sci_mask.flatten()
        self.logger.info(
            f"In science image, {sum(sci_mask_flatten)} pixels are masked out of {len(sci_mask_flatten)} ({sum(sci_mask_flatten) / len(sci_mask_flatten) * 100:.2f}%)"
        )

        ref_mask = self._create_mask(self.ref_image_file)
        ref_mask_flatten = ref_mask.flatten()
        self.logger.info(
            f"In reference image, {sum(ref_mask_flatten)} pixels are masked out of {len(ref_mask_flatten)} ({sum(ref_mask_flatten) / len(ref_mask_flatten) * 100:.2f}%)"
        )

        self.sci_mask_file = self._save_mask(sci_mask, self.sci_image_file)
        self.ref_mask_file = self._save_mask(ref_mask, self.ref_image_file)

        # Create common mask
        common_mask = sci_mask | ref_mask  # leave 0, mask 1

        self.common_mask_file = self._save_mask(common_mask, self.subt_image_file)
        self.common_mask = common_mask
        self.logger.info(f"Masks are saved.")

    def _create_mask(self, file):
        data = fits.getdata(file)
        return (data == 0).astype("uint8")

    def _save_mask(self, mask, image_file):
        image_name = os.path.basename(image_file)
        filename = os.path.join(self.path_tmp, PathHandler.mask(image_name))
        fits.writeto(filename, data=mask, overwrite=True)
        return filename

    def run_hotpants(self):
        st = time.time()
        self.logger.info(
            f"Running Hotpants for {os.path.basename(self.sci_image_file)} and {os.path.basename(self.ref_image_file)}"
        )

        out_conv_im = os.path.join(
            self.path_tmp,
            swap_ext(os.path.basename(self.ref_image_file), "conv.fits"),
        )
        external.hotpants(
            self.sci_image_file,
            self.ref_image_file,
            self.sci_mask_file,
            self.ref_mask_file,
            ssf=self.substamp_file,
            outim=self.subt_image_file,
            out_conv_im=out_conv_im,
            savexy=self.savexy_file,
            logger=self.logger,
        )

        self.logger.info(f"Hotpants completed in {time_diff_in_seconds(st)} seconds")

    def mask_unsubtracted(self):
        self.logger.info(f"Masking unsubtracted")
        # Apply final mask on both SUBT & CONV images
        mask = fits.getdata(self.common_mask_file)

        # Subt
        subt_data, subt_header = fits.getdata(self.subt_image_file, header=True)
        new_hddata = subt_data * (~mask + 2)
        fits.writeto(self.subt_image_file, new_hddata, header=subt_header, overwrite=True)

        # # Conv
        # hcdata, hchdr = fits.getdata(self.ref_image_file, header=True)
        # new_hcdata = hcdata * (~mask + 2)
        # fits.writeto(out_conv_im, new_hcdata, header=hchdr, overwrite=True)

    def update_header(self, add_version: bool = True):
        if add_version:
            from .. import __version__

            with fits.open(self.subt_image_file, mode="update") as hdul:
                header = hdul[0].header
                header["PIPE_VER"] = (str(__version__), "Last Run Sciproc Pipeline Version")

                from ..preprocess.utils import add_image_id, get_image_id
                from ..utils.header import remove_padded_header_key

                # direct parents; IMG cards here are inherited from the science image
                for prefix, comment, image in (
                    ("SCI", "Science image of the subtraction", self.sci_image_file),
                    ("REF", "Reference image of the subtraction", self.ref_image_file),
                ):
                    header[f"{prefix}IMG"] = (os.path.basename(image), comment)
                    image_id = get_image_id(image)
                    if image_id:
                        header[f"{prefix}IID"] = (image_id, f"IMAGEID of {prefix}IMG")

                add_image_id(header)  # fresh id so the diff never inherits the science image's IMAGEID
                remove_padded_header_key(header, "BACKPHOT")  # the science catalog's sky level, not the diff's
                hdul.flush()

    def plot_subtracted_image(self):
        subt_img = self.subt_image_file
        basename = os.path.basename(subt_img)
        path_to_plot = self.path.figure_dir_to_path / swap_ext(basename, "jpg")
        save_fits_as_figures(fits.getdata(subt_img), path_to_plot)
        self.logger.info(f"Subtracted image is plotted and saved in {path_to_plot}")
        return
