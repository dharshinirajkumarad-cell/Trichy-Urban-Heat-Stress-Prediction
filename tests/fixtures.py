"""SYNTHETIC TEST FIXTURES - NOT REAL DATA.

These generators exist only so the code can be tested without real downloads. Their output must
never be used for project results. Every fixture folder gets a FIXTURE_ONLY.txt marker and the
pipeline is run with --data-origin test_fixture so that the dashboard shows a warning banner.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

LON0, LAT0, STEP = 78.600, 10.760, 0.018   # 13 x 5 grid of "wards"
NCOL, NROW = 13, 5


def make_wards(n_cols=NCOL, n_rows=NROW) -> gpd.GeoDataFrame:
    rows, k = [], 1
    for r in range(n_rows):
        for c in range(n_cols):
            rows.append({"ward_id": k, "ward_name": f"Ward {k}",
                         "geometry": box(LON0 + c * STEP, LAT0 + r * STEP, LON0 + (c + 1) * STEP, LAT0 + (r + 1) * STEP)})
            k += 1
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def _write(path, arr, crs, transform, nodata=None):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, nodata=nodata) as d:
        d.write(arr.astype("float32"), 1)


def make_rasters(folder: Path, seed: int = 1):
    """LST (EPSG:4326, 0.005 deg), NDVI (same), rainfall (0.05 deg, coarse), population (UTM, 100 m)."""
    rng = np.random.RandomState(seed)
    folder.mkdir(parents=True, exist_ok=True)
    west, north = LON0 - 0.05, LAT0 + NROW * STEP + 0.05
    w = int((NCOL * STEP + 0.1) / 0.005)
    h = int((NROW * STEP + 0.1) / 0.005)
    yy, xx = np.mgrid[0:h, 0:w]
    ndvi = np.clip(0.55 - 0.004 * xx + 0.03 * rng.randn(h, w), 0.05, 0.9)
    lst = 33 + 6 * (0.6 - ndvi) + 0.4 * rng.randn(h, w)
    tr = from_origin(west, north, 0.005, 0.005)
    _write(folder / "Trichy_LST_HeatStress.tif", lst, "EPSG:4326", tr)
    _write(folder / "Trichy_NDVI.tif", ndvi, "EPSG:4326", tr)
    rain = 350 + 40 * rng.randn(5, 8)
    rain[0, 0] = np.nan
    _write(folder / "Trichy_Rainfall.tif", rain, "EPSG:4326", from_origin(west, north, 0.05, 0.05), nodata=np.nan)
    # population in UTM 44N, 100 m pixels
    from pyproj import Transformer
    x0, y0 = Transformer.from_crs("EPSG:4326", "EPSG:32644", always_xy=True).transform(west, north)
    ph, pw = 240, 400
    pop = 3 + 40 * np.exp(-((np.arange(pw)[None, :] - 150) ** 2) / 8000) * np.ones((ph, 1)) + rng.rand(ph, pw)
    _write(folder / "Trichy_Population.tif", pop, "EPSG:32644", from_origin(x0, y0, 100, 100))
    (folder / "FIXTURE_ONLY.txt").write_text("SYNTHETIC TEST DATA - not real observations.\n")


def make_daily(root: Path, wards: gpd.GeoDataFrame, years: int = 5, seed: int = 2):
    """Synthetic daily ward LST (with cloud gaps) and weather. LST depends on weather so a model can learn it."""
    rng = np.random.RandomState(seed)
    end = pd.Timestamp("2025-06-30")
    dates = pd.date_range(end - pd.Timedelta(days=365 * years), end, freq="D")
    n = len(dates)
    doy = dates.day_of_year.values
    base_tmax = 33 + 5 * np.sin(2 * np.pi * (doy - 80) / 365.25)
    tmax = base_tmax + np.convolve(rng.randn(n), np.ones(3) / 3, mode="same") * 2.0
    precip = np.where(rng.rand(n) < 0.15, rng.gamma(2, 6, n), 0.0)
    wx = pd.DataFrame({"date": dates, "temperature_2m_max": tmax, "temperature_2m_min": tmax - 8,
                       "precipitation_sum": precip, "shortwave_radiation_sum": 20 + 3 * rng.randn(n),
                       "wind_speed_10m_max": 12 + 2 * rng.randn(n), "apparent_temperature_max": tmax + 3,
                       "source": "fixture", "is_forecast": False})
    # 7 forecast days
    fdates = pd.date_range(end + pd.Timedelta(days=1), periods=7)
    fb = 36 + 0.3 * np.arange(7)
    fx = pd.DataFrame({"date": fdates, "temperature_2m_max": fb, "temperature_2m_min": fb - 8,
                       "precipitation_sum": [0, 0, 2, 0, 0, 5, 0.0], "shortwave_radiation_sum": 21.0,
                       "wind_speed_10m_max": 12.0, "apparent_temperature_max": fb + 3, "source": "fixture_forecast", "is_forecast": True})
    folder = root / "data" / "raw"
    (folder / "weather").mkdir(parents=True, exist_ok=True)
    (folder / "gee").mkdir(parents=True, exist_ok=True)
    wx.to_csv(folder / "weather" / "weather_archive.csv", index=False)
    fx.to_csv(folder / "weather" / "weather_forecast.csv", index=False)
    offs = rng.randn(len(wards)) * 0.8
    recs = []
    for i, wid in enumerate(wards["ward_id"]):
        lst = 0.9 * tmax + 4 + offs[i] + rng.randn(n) * 0.7
        cloud = rng.rand(n) < 0.3
        recs.append(pd.DataFrame({"ward_id": wid, "ward_name": f"Ward {wid}", "date": dates,
                                  "lst_c": np.where(cloud, np.nan, lst), "pixel_count": np.where(cloud, 0, 4)}))
    all_ = pd.concat(recs)
    for y, g in all_.groupby(all_["date"].dt.year):
        g.to_csv(folder / "gee" / f"ward_daily_lst_aqua_{y}.csv", index=False)
    (folder / "gee" / "FIXTURE_ONLY.txt").write_text("SYNTHETIC TEST DATA - not real observations.\n")


def make_fixture_project(root: Path, with_daily: bool = True) -> gpd.GeoDataFrame:
    root = Path(root)
    wards = make_wards()
    (root / "data" / "raw" / "boundaries").mkdir(parents=True, exist_ok=True)
    wards.to_file(root / "data" / "raw" / "boundaries" / "trichy_wards.geojson", driver="GeoJSON")
    make_rasters(root / "data" / "raw" / "rasters")
    if with_daily:
        make_daily(root, wards)
    return wards
