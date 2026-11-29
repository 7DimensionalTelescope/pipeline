import time

import numpy as np
from numba import njit
from astropy.table import Table

from .const import (
    ANNULUS_CLIP_SIGMA,
    ANNULUS_CORE_MIN_RADIUS,
    ANNULUS_EDGE,
    ANNULUS_GROWN,
    ANNULUS_GROWN_PX,
    ANNULUS_K,
    ANNULUS_KRON,
    ANNULUS_MAX_RIN,
    ANNULUS_MIN_PIXELS,
    ANNULUS_MIN_STARS,
    ANNULUS_NO_LEVEL,
    ANNULUS_R0,
    ANNULUS_R1,
    ANNULUS_STAR_CLASS,
)
from ..utils import time_diff_in_seconds


@njit(cache=True)
def _in_ellipse(xx, yy, xc, yc, a, b, cos_t, sin_t):
    vx, vy = xx - xc, yy - yc
    u = vx * cos_t + vy * sin_t
    v = -vx * sin_t + vy * cos_t
    return (u / a) ** 2 + (v / b) ** 2 <= 1.0


@njit(cache=True)
def paint_count(count, xc, yc, a, b, cos_t, sin_t):
    """Core ellipses over each pixel, counted up to 255."""
    h, w = count.shape
    for i in range(xc.size):
        dx = np.sqrt((a[i] * cos_t[i]) ** 2 + (b[i] * sin_t[i]) ** 2)
        dy = np.sqrt((a[i] * sin_t[i]) ** 2 + (b[i] * cos_t[i]) ** 2)
        x0 = max(0, int(np.floor(xc[i] - dx)))
        x1 = min(w, int(np.ceil(xc[i] + dx)) + 1)
        y0 = max(0, int(np.floor(yc[i] - dy)))
        y1 = min(h, int(np.ceil(yc[i] + dy)) + 1)
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                if count[yy, xx] < 255 and _in_ellipse(xx, yy, xc[i], yc[i], a[i], b[i], cos_t[i], sin_t[i]):
                    count[yy, xx] += 1


@njit(cache=True)
def _clipped_mean(values, sigma, floor):
    med = np.median(values)
    half = max(sigma * 1.482602218505602 * np.median(np.abs(values - med)), floor)
    total, kept = 0.0, 0
    for v in values:
        if med - half <= v <= med + half:
            total += v
            kept += 1
    return total / kept


@njit(cache=True)
def annulus_levels(data, bad, count, x, y, r_in, r_out, cx, cy, ca, cb, cos_t, sin_t, sigma, floor, n_min):
    """Clipped mean, pixels left and edge contact of each source's annulus; cores of other sources left out."""
    h, w = data.shape
    level = np.full(x.size, np.nan)
    npix = np.zeros(x.size, np.int32)
    edge = np.zeros(x.size, np.bool_)
    buf = np.empty(4096)
    for i in range(x.size):
        r2_in, r2_out = r_in[i] ** 2, r_out[i] ** 2
        n = 0
        for yy in range(int(np.floor(y[i] - r_out[i])), int(np.ceil(y[i] + r_out[i])) + 1):
            for xx in range(int(np.floor(x[i] - r_out[i])), int(np.ceil(x[i] + r_out[i])) + 1):
                r2 = (xx - x[i]) ** 2 + (yy - y[i]) ** 2
                if r2 < r2_in or r2 >= r2_out:
                    continue
                if yy < 0 or yy >= h or xx < 0 or xx >= w or not np.isfinite(data[yy, xx]):
                    edge[i] = True
                    continue
                if bad[yy, xx]:
                    continue
                c = int(count[yy, xx])
                if 0 < c < 255 and _in_ellipse(xx, yy, cx[i], cy[i], ca[i], cb[i], cos_t[i], sin_t[i]):
                    c -= 1
                if c > 0:
                    continue
                if n == buf.size:
                    grown = np.empty(2 * n)
                    grown[:n] = buf
                    buf = grown
                buf[n] = data[yy, xx]
                n += 1
        npix[i] = n
        if n >= n_min:
            level[i] = _clipped_mean(buf[:n], sigma, floor)
    return level, npix, edge


def _column(table: Table, key: str) -> np.ndarray:
    return np.asarray(table[key], dtype=np.float64)


def _set_columns(catalog: Table, level, npix, flags) -> None:
    catalog["BACKGROUND_ANNULUS"] = np.asarray(level, np.float32)
    catalog["NPIX_ANNULUS"] = np.asarray(npix, np.int32)
    catalog["FLAGS_ANNULUS"] = np.asarray(flags, np.int16)


def no_annulus_sky(catalog: Table) -> None:
    """Annulus columns of a catalog not referred."""
    n = len(catalog)
    _set_columns(catalog, np.full(n, np.nan), np.zeros(n), np.full(n, ANNULUS_NO_LEVEL))


def annulus_sky(catalog: Table, ellipses: Table, data, bad, skysig, clip_floor, aperture_radius, logger) -> None:
    """Annulus sky level, pixel count and flags per source, in place."""
    from ..imcoadd.source_mask import optimized_radius_for_point_sources_with_known_profile

    start_time = time.time()
    r_0, r_1 = ANNULUS_R0 * aperture_radius, ANNULUS_R1 * aperture_radius
    r50 = _column(catalog, "FLUX_RADIUS_50")
    usable = np.isfinite(r50) & (r50 > 0)
    star = usable & (_column(catalog, "CLASS_STAR") >= ANNULUS_STAR_CLASS) & (np.asarray(catalog["FLAGS"]) == 0)
    r_ext = np.zeros(len(catalog))
    if star.sum() >= ANNULUS_MIN_STARS:
        r_ext[usable] = np.sqrt(np.maximum(0.0, r50[usable] ** 2 - np.median(r50[star]) ** 2))
    else:
        logger.info(f"{int(star.sum())} stars for R50_star; every annulus starts at {r_0:.2f} px")
    r_in = np.sqrt(r_0**2 + (ANNULUS_K * r_ext) ** 2)
    r_out = np.sqrt(r_in**2 + r_1**2 - r_0**2)

    core = optimized_radius_for_point_sources_with_known_profile(
        ellipses["FLUX_AUTO"], ellipses["AWIN_IMAGE"], skysig, k_thresh=1
    )
    axis_ratio = _column(ellipses, "B_IMAGE") / _column(ellipses, "A_IMAGE")
    ca = np.maximum(core * _column(ellipses, "MASK_SCALE_MAJOR"), ANNULUS_CORE_MIN_RADIUS)
    cb = np.maximum(core * axis_ratio * _column(ellipses, "MASK_SCALE_MINOR"), ANNULUS_CORE_MIN_RADIUS)
    theta = np.radians(_column(ellipses, "THETA_IMAGE"))
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cx, cy = _column(ellipses, "X_IMAGE") - 1.0, _column(ellipses, "Y_IMAGE") - 1.0
    count = np.zeros(data.shape, dtype=np.uint8)
    paint_count(count, cx, cy, ca, cb, cos_t, sin_t)

    x, y = _column(catalog, "X_IMAGE") - 1.0, _column(catalog, "Y_IMAGE") - 1.0
    near = r_in <= ANNULUS_MAX_RIN
    level, npix, edge = np.full(len(catalog), np.nan), np.zeros(len(catalog), np.int32), np.zeros(len(catalog), bool)
    level[near], npix[near], edge[near] = annulus_levels(
        data, bad, count, x[near], y[near], r_in[near], r_out[near],
        cx[near], cy[near], ca[near], cb[near], cos_t[near], sin_t[near],
        ANNULUS_CLIP_SIGMA, clip_floor, ANNULUS_MIN_PIXELS,
    )  # fmt: skip
    has_level = npix >= ANNULUS_MIN_PIXELS
    kron_axis = _column(catalog, "KRON_RADIUS") * _column(catalog, "A_IMAGE")
    flags = (
        np.where(has_level, 0, ANNULUS_NO_LEVEL)
        | np.where(edge, ANNULUS_EDGE, 0)
        | np.where(r_in - r_0 > ANNULUS_GROWN_PX, ANNULUS_GROWN, 0)
        | np.where(kron_axis > r_in, ANNULUS_KRON, 0)
    )
    _set_columns(catalog, level, npix, flags)
    logger.info(
        f"Annulus sky: {int(has_level.sum())} sources with a level, {int((~has_level).sum())} without "
        f"in {time_diff_in_seconds(start_time)} seconds"
    )
