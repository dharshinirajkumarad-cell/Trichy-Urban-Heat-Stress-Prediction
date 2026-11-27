"""Raster/table preprocessing helpers (no project-specific assumptions)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject

log = logging.getLogger(__name__)


# ------------------------------------------------------------ inspection --
def inspect_raster(path) -> dict:
    """Basic facts about a raster; never modifies it."""
    with rasterio.open(path) as s:
        a = s.read(1, masked=True).astype("float64")
        a = np.ma.masked_invalid(a)
        v = a.compressed()
        return {
            "path": str(path), "crs": str(s.crs) if s.crs else None, "width": s.width,
            "height": s.height, "bands": s.count, "dtype": s.dtypes[0], "nodata": s.nodata,
            "res_x": s.res[0], "res_y": s.res[1], "bounds": tuple(s.bounds),
            "is_geographic": bool(s.crs.is_geographic) if s.crs else None,
            "valid_pixels": int(v.size), "total_pixels": int(a.size),
            "valid_fraction": float(v.size / a.size) if a.size else 0.0,
            "min": float(v.min()) if v.size else None,
            "median": float(np.median(v)) if v.size else None,
            "max": float(v.max()) if v.size else None,
            "mean": float(v.mean()) if v.size else None,
            "std": float(v.std()) if v.size else None,
        }


# ------------------------------------------------------- nodata / units ---
def clean_array(arr: np.ndarray, nodata=None, valid_range=None) -> tuple[np.ndarray, dict]:
    """Return float array with nodata / non-finite / out-of-range values set to NaN.

    Nothing is filled or imputed. The returned dict counts what was removed so
    it can be reported.
    """
    a = np.asarray(arr, dtype="float64").copy()
    n_nodata = int(np.isclose(a, nodata).sum()) if nodata is not None and np.isfinite(nodata) else 0
    if nodata is not None and np.isfinite(nodata):
        a[np.isclose(a, nodata)] = np.nan
    n_nonfinite = int((~np.isfinite(a)).sum()) - n_nodata
    a[~np.isfinite(a)] = np.nan
    n_range = 0
    if valid_range is not None:
        lo, hi = valid_range
        bad = np.isfinite(a) & ((a < lo) | (a > hi))
        n_range = int(bad.sum())
        a[bad] = np.nan
    return a, {"nodata_values": n_nodata, "non_finite": max(n_nonfinite, 0), "out_of_range": n_range}


def harmonise_lst_units(arr: np.ndarray) -> tuple[np.ndarray, str]:
    """Convert LST to deg C if it looks like Kelvin (median > 200). Reported, never silent."""
    med = np.nanmedian(arr)
    if med > 200:
        return arr - 273.15, "Kelvin -> Celsius (median > 200)"
    return arr, "already Celsius (median < 200)"


# ---------------------------------------------------- reproject / align ----
def reproject_raster(src_path, dst_path, dst_crs: str, resampling=Resampling.bilinear,
                     resolution: float | None = None) -> Path:
    """Reproject a single-band raster to dst_crs. NoData becomes NaN (float32 output)."""
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src_path) as s:
        transform, w, h = calculate_default_transform(
            s.crs, dst_crs, s.width, s.height, *s.bounds, resolution=resolution)
        data = s.read(1).astype("float32")
        if s.nodata is not None and np.isfinite(s.nodata):
            data[np.isclose(data, s.nodata)] = np.nan
        out = np.full((h, w), np.nan, dtype="float32")
        reproject(data, out, src_transform=s.transform, src_crs=s.crs, dst_transform=transform,
                  dst_crs=dst_crs, resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan)
        profile = s.profile.copy()
        profile.update(crs=dst_crs, transform=transform, width=w, height=h, dtype="float32",
                       nodata=np.nan, count=1, compress="deflate")
        profile.pop("tiled", None)
        with rasterio.open(dst_path, "w", **profile) as d:
            d.write(out, 1)
    return dst_path


def align_to_reference(src_path, ref_path, dst_path, resampling=Resampling.bilinear) -> Path:
    """Resample src onto exactly the grid (CRS, extent, resolution) of ref."""
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ref_path) as r, rasterio.open(src_path) as s:
        data = s.read(1).astype("float32")
        if s.nodata is not None and np.isfinite(s.nodata):
            data[np.isclose(data, s.nodata)] = np.nan
        out = np.full((r.height, r.width), np.nan, dtype="float32")
        reproject(data, out, src_transform=s.transform, src_crs=s.crs, dst_transform=r.transform,
                  dst_crs=r.crs, resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan)
        profile = r.profile.copy()
        profile.update(dtype="float32", nodata=np.nan, count=1, compress="deflate")
        profile.pop("tiled", None)
        with rasterio.open(dst_path, "w", **profile) as d:
            d.write(out, 1)
    return dst_path


# ------------------------------------------------------------- outliers ---
def detect_outliers(values, method: str = "iqr", k: float = 1.5) -> np.ndarray:
    """Boolean mask of outliers. Outliers are FLAGGED, not deleted.

    iqr: outside [Q1 - k*IQR, Q3 + k*IQR];  mad: |x - median| > k_mad * 1.4826 * MAD
    (use k=3.5 for mad).
    """
    x = np.asarray(values, dtype="float64")
    mask = np.zeros(x.shape, dtype=bool)
    ok = np.isfinite(x)
    if ok.sum() < 4:
        return mask
    if method == "iqr":
        q1, q3 = np.nanpercentile(x[ok], [25, 75])
        iqr = q3 - q1
        mask[ok] = (x[ok] < q1 - k * iqr) | (x[ok] > q3 + k * iqr)
    elif method == "mad":
        med = np.nanmedian(x[ok])
        mad = np.nanmedian(np.abs(x[ok] - med)) * 1.4826
        if mad == 0:
            return mask
        mask[ok] = np.abs(x[ok] - med) > k * mad
    else:
        raise ValueError("method must be 'iqr' or 'mad'")
    return mask


# -------------------------------------------------------- normalisation ---
def minmax_bounds(values) -> tuple[float, float]:
    x = np.asarray(values, dtype="float64")
    return float(np.nanmin(x)), float(np.nanmax(x))


def normalize(values, bounds: tuple[float, float] | None = None, clip: bool = True) -> np.ndarray:
    """(x - lo) / (hi - lo). If bounds is None, uses the min/max of values.

    Pass FIXED bounds (e.g. from historical data) so different dates/runs stay comparable.
    Constant input returns NaN rather than a fabricated spread.
    """
    x = np.asarray(values, dtype="float64")
    lo, hi = bounds if bounds is not None else minmax_bounds(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.full(x.shape, np.nan)
    z = (x - lo) / (hi - lo)
    return np.clip(z, 0.0, 1.0) if clip else z


def summarize_missing(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    s = df.isna().sum()
    return pd.DataFrame({"missing": s, "missing_pct": (100 * s / n).round(2)})
