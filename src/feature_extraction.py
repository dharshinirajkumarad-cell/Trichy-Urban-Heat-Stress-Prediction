"""Ward-wise zonal statistics for all environmental rasters.

Key design point: wards (~2-3 km2 on average) are small compared with 1 km MODIS and
~5 km CHIRPS pixels. A plain "pixel centre inside polygon" rule leaves many wards with
NO pixel at all (this is why most wards had NaN rainfall in the original notebook).
Every ward therefore goes through an explicit fallback chain and the method that was used
is stored in a `<name>_method` column, so coarse-pixel assumptions are visible:

    centre   : pixel centres inside the ward polygon
    touched  : any pixel touched by the polygon (all_touched=True)
    nearest  : the pixel containing the ward centroid
    missing  : nothing available -> NaN (never filled with a made-up number)
"""
from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as rio_mask

from . import config, preprocessing as pp

log = logging.getLogger(__name__)
STATS = ("mean", "median", "min", "max", "std")


def _stats(vals: np.ndarray) -> dict:
    return {"mean": float(np.mean(vals)), "median": float(np.median(vals)),
            "min": float(np.min(vals)), "max": float(np.max(vals)),
            "std": float(np.std(vals)), "count": int(vals.size)}


def _masked_values(src, geom, all_touched: bool, valid_range=None):
    try:
        arr, _ = rio_mask(src, [geom], crop=True, all_touched=all_touched, filled=False)
    except ValueError:  # polygon does not overlap raster
        return np.array([])
    a = np.ma.masked_invalid(arr[0].astype("float64"))
    if src.nodata is not None and np.isfinite(src.nodata):
        a = np.ma.masked_where(np.isclose(a.filled(np.nan), src.nodata), a)
    v = a.compressed()
    v = v[np.isfinite(v)]
    if valid_range is not None:
        v = v[(v >= valid_range[0]) & (v <= valid_range[1])]
    return v


def zonal_table(wards: gpd.GeoDataFrame, raster_path, name: str, valid_range=None,
                lst_to_celsius: bool = False) -> pd.DataFrame:
    """Zonal stats of one raster for every ward -> DataFrame indexed by ward_id."""
    rows = []
    with rasterio.open(raster_path) as src:
        w = wards.to_crs(src.crs)
        for wid, geom in zip(w["ward_id"], w.geometry):
            row = {"ward_id": int(wid)}
            vals, method = _masked_values(src, geom, False, valid_range), "centre"
            if vals.size == 0:
                vals, method = _masked_values(src, geom, True, valid_range), "touched"
            if vals.size == 0:
                c = geom.centroid
                try:
                    v = next(src.sample([(c.x, c.y)], indexes=1, masked=True))[0]
                    v = np.ma.masked_invalid(v)
                    vv = np.array([]) if np.ma.is_masked(v) else np.array([float(v)])
                    if vv.size and valid_range is not None and not (valid_range[0] <= vv[0] <= valid_range[1]):
                        vv = np.array([])
                    vals, method = vv, "nearest"
                except Exception:
                    vals = np.array([])
            if lst_to_celsius and vals.size and np.median(vals) > 200:
                vals = vals - 273.15
            if vals.size == 0:
                row.update({f"{name}_{k}": np.nan for k in STATS})
                row.update({f"{name}_count": 0, f"{name}_method": "missing"})
            else:
                st = _stats(vals)
                row.update({f"{name}_{k}": st[k] for k in STATS})
                row.update({f"{name}_count": st["count"], f"{name}_method": method})
            rows.append(row)
    return pd.DataFrame(rows)


def pixel_area_km2(raster_path) -> float:
    """Pixel area in km2; raster must be in a projected (metric) CRS."""
    with rasterio.open(raster_path) as s:
        if s.crs is None or s.crs.is_geographic:
            raise ValueError("pixel_area_km2 needs a projected raster; reproject first")
        return abs(s.res[0] * s.res[1]) / 1e6


def ward_areas_km2(wards: gpd.GeoDataFrame) -> pd.DataFrame:
    a = wards.to_crs(config.PROJECTED_CRS).geometry.area / 1e6
    return pd.DataFrame({"ward_id": wards["ward_id"].astype(int).values, "area_km2": a.values})


def prepare_rasters(raster_paths: dict, out_dir=None, dst_crs: str = config.PROJECTED_CRS) -> dict:
    """Reproject every raster to the metric project CRS. Returns {kind: aligned_path}."""
    from .preprocessing import reproject_raster
    from rasterio.warp import Resampling
    out_dir = Path(out_dir or config.DATA_PROCESSED / "rasters_aligned")
    out = {}
    for kind, p in raster_paths.items():
        # population is a count per pixel: use 'average' to keep it comparable to the source grid
        rs = Resampling.average if kind == "pop" else Resampling.bilinear
        out[kind] = reproject_raster(p, out_dir / f"{kind}_{dst_crs.replace(':', '')}.tif", dst_crs, rs)
    return out


def build_ward_features(wards: gpd.GeoDataFrame, raster_paths: dict, out_csv=None,
                        reproject: bool = True) -> pd.DataFrame:
    """Merge all ward-wise environmental statistics into one table.

    raster_paths: {"lst": path, "ndvi": path, "rain": path, "pop": path}; missing kinds are skipped
    with a warning (HSI needs at least lst, ndvi and pop).
    Columns: ward_id, ward_name, area_km2, lst_*, ndvi_*, rain_*, pop_*, pop_density_per_km2.
    """
    wards = wards.copy()
    wards["ward_id"] = wards["ward_id"].astype(int)
    table = wards[["ward_id", "ward_name"]].merge(ward_areas_km2(wards), on="ward_id")
    rp = prepare_rasters(raster_paths) if reproject else dict(raster_paths)
    for kind, path in rp.items():
        vr = config.VALID_RANGES.get(kind)
        z = zonal_table(wards, path, kind, valid_range=vr, lst_to_celsius=(kind == "lst"))
        if kind == "pop":
            # density = mean persons per pixel / pixel area (robust to partial pixel coverage)
            z["pop_density_per_km2"] = z["pop_mean"] / pixel_area_km2(path)
            z["pop_est_total"] = z["pop_mean"] * table.set_index("ward_id").loc[z["ward_id"], "area_km2"].values / pixel_area_km2(path)
        table = table.merge(z, on="ward_id", how="left")
    for kind in raster_paths:
        if kind not in ("lst", "ndvi", "rain", "pop"):
            log.warning("Unknown raster kind %s", kind)
    missing = {"lst", "ndvi", "pop"} - set(raster_paths)
    if missing:
        log.warning("Missing rasters for HSI: %s", sorted(missing))
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_csv, index=False)
    return table


def load_wards(path=None) -> gpd.GeoDataFrame:
    g = gpd.read_file(path or config.WARD_FILE)
    g["ward_id"] = g["ward_id"].astype(int)
    return g
