"""Google Earth Engine exports for the Tiruchirappalli heat-stress project.

NOTE: this script needs YOUR Earth Engine account. It cannot run without
authentication. It was written against the public Earth Engine Python API but
has not been executed against a live account by the author of this repository
-- read the printed task list and check each task in the Earth Engine Tasks tab.

Usage (Colab or VS Code terminal):

    pip install earthengine-api geopandas
    python gee/gee_export.py --project YOUR_GCP_PROJECT_ID --what static
    python gee/gee_export.py --project YOUR_GCP_PROJECT_ID --what daily \
        --start 2016-01-01 --end 2026-11-15

First run opens a browser to authenticate (ee.Authenticate). In Colab it shows
a link and asks you to paste a code. Nothing is stored in this repository.

Outputs go to your Google Drive folder "Trichy_Heat_Data". Download them and
save them where data/README.md says.

What is exported
----------------
static  -> 4 GeoTIFFs (EPSG:32644), used for the spatial Heat Stress Index
           Trichy_LST_Landsat_Summer.tif   Landsat 8+9 ST_B10 median, deg C, 30 m
           Trichy_NDVI_Sentinel2.tif       Sentinel-2 SR median NDVI, 10 m
           Trichy_Rainfall_CHIRPS.tif      CHIRPS mean annual rainfall, mm, ~5.5 km
           Trichy_Population_WorldPop.tif  WorldPop persons/pixel, 100 m, year 2020
daily   -> ward-level CSV time series, used for forecasting
           ward_daily_lst_<sensor>_<year>.csv   MODIS LST (Terra 10:30 / Aqua 13:30)
           ward_ndvi_modis_16day_<year>.csv     MODIS 16-day NDVI
           ward_daily_chirps_<year>.csv         CHIRPS daily rainfall
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import ee

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WARDS = ROOT / "data" / "raw" / "boundaries" / "trichy_wards.geojson"
DRIVE_FOLDER = "Trichy_Heat_Data"
EXPORT_CRS = "EPSG:32644"

IDS = {
    "terra": "MODIS/061/MOD11A1",
    "aqua": "MODIS/061/MYD11A1",
    "l8": "LANDSAT/LC08/C02/T1_L2",
    "l9": "LANDSAT/LC09/C02/T1_L2",
    "modis_ndvi": "MODIS/061/MOD13Q1",
    "s2": "COPERNICUS/S2_SR_HARMONIZED",
    "chirps": "UCSB-CHG/CHIRPS/DAILY",
    "worldpop": "WorldPop/GP/100m/pop",
}


# ---------------------------------------------------------------- helpers --
def init_ee(project: str) -> None:
    try:
        ee.Initialize(project=project)
    except Exception:  # not authenticated yet
        ee.Authenticate()
        ee.Initialize(project=project)


def load_wards(path: Path) -> ee.FeatureCollection:
    """Load the standardised ward GeoJSON (ward_id, ward_name) as an ee.FeatureCollection."""
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    feats = []
    for f in gj["features"]:
        p = f["properties"]
        feats.append({
            "type": "Feature",
            "geometry": f["geometry"],
            "properties": {"ward_id": int(p["ward_id"]), "ward_name": str(p["ward_name"])},
        })
    return ee.FeatureCollection({"type": "FeatureCollection", "features": feats})


def _start(task: ee.batch.Task, label: str) -> None:
    task.start()
    print(f"  started: {label}  (id={task.id})")


# --------------------------------------------------------------- static ---
def _mask_landsat(img):
    qa = img.select("QA_PIXEL")
    # bits: 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow
    bad = qa.bitwiseAnd(0b11110).neq(0)
    return img.updateMask(bad.Not())


def _landsat_lst_c(img):
    # Collection 2 Level 2: ST = ST_B10 * 0.00341802 + 149.0  (Kelvin)
    st = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15)
    return st.rename("LST_C").copyProperties(img, ["system:time_start"])


def landsat_lst_composite(region, years, months):
    col = (ee.ImageCollection(IDS["l8"]).merge(ee.ImageCollection(IDS["l9"]))
           .filterBounds(region)
           .filter(ee.Filter.calendarRange(years[0], years[1], "year"))
           .filter(ee.Filter.calendarRange(months[0], months[1], "month"))
           .filter(ee.Filter.lt("CLOUD_COVER", 40))
           .map(_mask_landsat).map(_landsat_lst_c))
    return col.median().clip(region)


def _mask_s2(img):
    scl = img.select("SCL")
    ok = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6))  # vegetation, bare soil, water
    return img.updateMask(ok)


def sentinel2_ndvi_composite(region, years, months):
    col = (ee.ImageCollection(IDS["s2"]).filterBounds(region)
           .filter(ee.Filter.calendarRange(years[0], years[1], "year"))
           .filter(ee.Filter.calendarRange(months[0], months[1], "month"))
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
           .map(_mask_s2)
           .map(lambda i: i.normalizedDifference(["B8", "B4"]).rename("NDVI")))
    return col.median().clip(region)


def chirps_mean_annual(region, years):
    n_years = years[1] - years[0] + 1
    col = (ee.ImageCollection(IDS["chirps"])
           .filterDate(f"{years[0]}-01-01", f"{years[1]}-12-31").select("precipitation"))
    return col.sum().divide(n_years).rename("RAIN_MM_YR").clip(region)


def worldpop_2020(region):
    col = (ee.ImageCollection(IDS["worldpop"])
           .filter(ee.Filter.eq("country", "IND")).filter(ee.Filter.eq("year", 2020)))
    return col.mosaic().select("population").rename("POP").clip(region)


def export_static(wards, years, months):
    region = wards.geometry().bounds().buffer(1000)
    jobs = [
        ("Trichy_LST_Landsat_Summer", landsat_lst_composite(region, years, months), 30),
        ("Trichy_NDVI_Sentinel2", sentinel2_ndvi_composite(region, years, months), 10),
        ("Trichy_Rainfall_CHIRPS", chirps_mean_annual(region, years), 5566),
        ("Trichy_Population_WorldPop", worldpop_2020(region), 100),
    ]
    for name, image, scale in jobs:
        task = ee.batch.Export.image.toDrive(
            image=image.toFloat(), description=name, folder=DRIVE_FOLDER,
            fileNamePrefix=name, region=region, scale=scale, crs=EXPORT_CRS,
            maxPixels=1e10, fileFormat="GeoTIFF")
        _start(task, name)


# --------------------------------------------------------------- daily ----
def _modis_lst_c(img):
    qc = img.select("QC_Day")
    good = qc.bitwiseAnd(0b11).lte(1)  # 00 = good, 01 = other quality; 10/11 = no/cloudy
    lst = img.select("LST_Day_1km").multiply(0.02).subtract(273.15).rename("lst_c")
    return lst.updateMask(good).copyProperties(img, ["system:time_start"])


def _reduce_daily(col, band, wards, scale, value_name):
    """Per-image zonal mean + pixel count for every ward -> flat FeatureCollection."""
    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)

    def per_image(img):
        date = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")
        red = img.select(band).reduceRegions(collection=wards, reducer=reducer, scale=scale)
        return red.map(lambda f: ee.Feature(None, {
            "ward_id": f.get("ward_id"), "ward_name": f.get("ward_name"),
            "date": date, value_name: f.get("mean"), "pixel_count": f.get("count")}))

    return col.map(per_image).flatten()


def export_daily_lst(wards, start_year, end_year, end_date):
    for sensor in ("terra", "aqua"):
        for year in range(start_year, end_year + 1):
            a, b = f"{year}-01-01", min(f"{year}-12-31", end_date)
            if a > end_date:
                continue
            col = ee.ImageCollection(IDS[sensor]).filterDate(a, b).map(_modis_lst_c)
            fc = _reduce_daily(col, "lst_c", wards, 1000, "lst_c")
            name = f"ward_daily_lst_{sensor}_{year}"
            task = ee.batch.Export.table.toDrive(
                collection=fc, description=name, folder=DRIVE_FOLDER, fileNamePrefix=name,
                fileFormat="CSV", selectors=["ward_id", "ward_name", "date", "lst_c", "pixel_count"])
            _start(task, name)


def export_modis_ndvi(wards, start_year, end_year, end_date):
    def scale_ndvi(img):
        qa = img.select("SummaryQA").lte(1)  # 0 good, 1 marginal
        return (img.select("NDVI").multiply(0.0001).rename("ndvi")
                .updateMask(qa).copyProperties(img, ["system:time_start"]))

    for year in range(start_year, end_year + 1):
        a, b = f"{year}-01-01", min(f"{year}-12-31", end_date)
        if a > end_date:
            continue
        col = ee.ImageCollection(IDS["modis_ndvi"]).filterDate(a, b).map(scale_ndvi)
        fc = _reduce_daily(col, "ndvi", wards, 250, "ndvi")
        name = f"ward_ndvi_modis_16day_{year}"
        task = ee.batch.Export.table.toDrive(
            collection=fc, description=name, folder=DRIVE_FOLDER, fileNamePrefix=name,
            fileFormat="CSV", selectors=["ward_id", "ward_name", "date", "ndvi", "pixel_count"])
        _start(task, name)


def export_chirps_daily(wards, start_year, end_year, end_date):
    for year in range(start_year, end_year + 1):
        a, b = f"{year}-01-01", min(f"{year}-12-31", end_date)
        if a > end_date:
            continue
        col = ee.ImageCollection(IDS["chirps"]).filterDate(a, b)
        fc = _reduce_daily(col, "precipitation", wards, 5566, "rain_mm")
        name = f"ward_daily_chirps_{year}"
        task = ee.batch.Export.table.toDrive(
            collection=fc, description=name, folder=DRIVE_FOLDER, fileNamePrefix=name,
            fileFormat="CSV", selectors=["ward_id", "ward_name", "date", "rain_mm", "pixel_count"])
        _start(task, name)


# ----------------------------------------------------------------- CLI ----
def main(argv=None):
    today = dt.date.today()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="Your Google Cloud project ID registered for Earth Engine")
    ap.add_argument("--wards", default=str(DEFAULT_WARDS), help="Standardised ward GeoJSON")
    ap.add_argument("--what", choices=["static", "daily", "all"], default="all")
    ap.add_argument("--start", default="2016-01-01", help="Daily series start (YYYY-MM-DD)")
    ap.add_argument("--end", default=(today - dt.timedelta(days=7)).isoformat(),
                    help="Daily series end; default = today-7 (MODIS/CHIRPS latency)")
    ap.add_argument("--static-years", nargs=2, type=int, default=[2019, 2025], metavar=("FROM", "TO"),
                    help="Years used for static composites")
    ap.add_argument("--static-months", nargs=2, type=int, default=[3, 5], metavar=("FROM", "TO"),
                    help="Months for LST/NDVI composites (3 5 = Mar-May, hot pre-monsoon season)")
    a = ap.parse_args(argv)

    if not Path(a.wards).exists():
        sys.exit(f"Ward file not found: {a.wards}\nRun: python -m src.data_collection wards-standardize ...")
    init_ee(a.project)
    wards = load_wards(Path(a.wards))
    print(f"Loaded {wards.size().getInfo()} wards")

    if a.what in ("static", "all"):
        print("Static rasters:")
        export_static(wards, tuple(a.static_years), tuple(a.static_months))
    if a.what in ("daily", "all"):
        y0, y1 = int(a.start[:4]), int(a.end[:4])
        print("Daily ward time series:")
        export_daily_lst(wards, y0, y1, a.end)
        export_modis_ndvi(wards, y0, y1, a.end)
        export_chirps_daily(wards, y0, y1, a.end)
    print(f"\nMonitor: https://code.earthengine.google.com/tasks  -> files appear in Drive/{DRIVE_FOLDER}")


if __name__ == "__main__":
    main()
