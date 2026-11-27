"""Central configuration: paths, constants, dataset IDs.

Everything that might change between runs lives here, so the pipeline can
be re-run on new data without editing any other file.
"""
import os
from pathlib import Path

# TRICHY_PROJECT_ROOT lets tests run the whole pipeline in a temp folder.
ROOT = Path(os.environ.get("TRICHY_PROJECT_ROOT", Path(__file__).resolve().parents[1]))

# ---- folders -------------------------------------------------------------
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RAW_GEE = DATA_RAW / "gee"
RAW_WEATHER = DATA_RAW / "weather"
RAW_BOUNDARIES = DATA_RAW / "boundaries"
RAW_RASTERS = DATA_RAW / "rasters"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
RESULTS_MAPS = RESULTS / "maps"
RESULTS_GRAPHS = RESULTS / "graphs"
RESULTS_PRED = RESULTS / "predictions"
RESULTS_VALIDATION = RESULTS / "validation"

# ---- study area ----------------------------------------------------------
CITY_NAME = "Tiruchirappalli"
EXPECTED_WARDS = 65
CITY_CENTRE_LAT = 10.8050   # used ONLY for city-scale weather API calls
CITY_CENTRE_LON = 78.6856
GEOGRAPHIC_CRS = "EPSG:4326"
PROJECTED_CRS = "EPSG:32644"  # WGS84 / UTM zone 44N (78-84 E): metric CRS for areas
# Rough sanity box for Tiruchirappalli (lon_min, lat_min, lon_max, lat_max)
STUDY_BBOX = (78.55, 10.70, 78.85, 10.95)

# ---- raster file names ------------------------------------------------------
# The first existing candidate is used. Candidates 2+ are the file names you
# already have from the original notebook (MODIS 1 km LST/NDVI, CHIRPS, WorldPop).
RASTER_CANDIDATES = {
    "lst":  ["Trichy_LST_Landsat_Summer.tif", "Trichy_LST_HeatStress.tif"],
    "ndvi": ["Trichy_NDVI_Sentinel2.tif", "Trichy_NDVI.tif"],
    "rain": ["Trichy_Rainfall_CHIRPS.tif", "Trichy_Rainfall.tif"],
    "pop":  ["Trichy_Population_WorldPop.tif", "Trichy_Population.tif"],
}


def resolve_rasters(folder=None):
    """Return {kind: Path} for rasters that exist (first matching candidate)."""
    folder = Path(folder) if folder else RAW_RASTERS
    out = {}
    for kind, names in RASTER_CANDIDATES.items():
        for n in names:
            if (folder / n).exists():
                out[kind] = folder / n
                break
    return out


WARD_FILE = RAW_BOUNDARIES / "trichy_wards.geojson"

# ---- physically plausible value ranges (used by validation) --------------
VALID_RANGES = {
    "lst":  (15.0, 65.0),     # degrees Celsius (land surface temperature)
    "ndvi": (-0.2, 1.0),
    "rain": (0.0, 3000.0),    # mm over the aggregation period
    "pop":  (0.0, 5000.0),    # persons per 100 m WorldPop pixel
}

# ---- Earth Engine collection IDs (verify in the GEE catalogue) -----------
GEE_DATASETS = {
    "lst_terra_daily": "MODIS/061/MOD11A1",
    "lst_aqua_daily": "MODIS/061/MYD11A1",
    "lst_landsat8": "LANDSAT/LC08/C02/T1_L2",
    "lst_landsat9": "LANDSAT/LC09/C02/T1_L2",
    "ndvi_modis": "MODIS/061/MOD13Q1",
    "ndvi_sentinel2": "COPERNICUS/S2_SR_HARMONIZED",
    "rainfall": "UCSB-CHG/CHIRPS/DAILY",
    "population": "WorldPop/GP/100m/pop",
}

# ---- weather API (city scale) --------------------------------------------
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
WEATHER_DAILY_VARS = [
    "temperature_2m_max", "temperature_2m_min", "precipitation_sum",
    "shortwave_radiation_sum", "wind_speed_10m_max", "apparent_temperature_max",
]

# ---- forecasting ---------------------------------------------------------
FORECAST_HORIZON = 7
RANDOM_STATE = 42

# ---- output files --------------------------------------------------------
WARD_FEATURES_CSV = DATA_PROCESSED / "ward_features.csv"
WARD_HSI_CSV = DATA_PROCESSED / "ward_hsi.csv"
DAILY_PANEL_CSV = DATA_PROCESSED / "ward_daily_panel.csv"
HSI_REFERENCE_JSON = DATA_PROCESSED / "hsi_reference.json"
FORECAST_CSV = RESULTS_PRED / "seven_day_forecast.csv"
RUN_METADATA_JSON = RESULTS / "RUN_METADATA.json"
