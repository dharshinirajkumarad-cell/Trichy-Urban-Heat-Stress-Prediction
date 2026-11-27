# Data guide (what to download, what to name it, where to save it)

Large rasters are NOT committed to Git (see `.gitignore`). Obtain them as below.

## Files you already have (from the original notebook) - save in `data/raw/rasters/`
| File | What it is (verified by inspecting the files) |
|---|---|
| `Trichy_LST_HeatStress.tif` | 1 km MODIS-type daytime LST, deg C, EPSG:4326 |
| `Trichy_NDVI.tif` | 1 km NDVI |
| `Trichy_Rainfall.tif` | ~5 km CHIRPS-type rainfall, mm (accumulation period unknown) |
| `Trichy_Population.tif` | 100 m WorldPop-type, persons per pixel (year unknown) |

The pipeline accepts these names, **or** the higher-resolution names below (preferred if present).

## 1. Ward boundaries (REQUIRED, not yet supplied) - `data/raw/boundaries/`
* You previously used `export.json` (OpenStreetMap admin_level=10 relations). Save it as
  `data/raw/boundaries/export.json`, then:
  `python -m src.data_collection wards-standardize --input data/raw/boundaries/export.json`
  -> creates `trichy_wards.geojson` (ward_id, ward_name).
* No file? With internet: `python -m src.data_collection wards-overpass` (queries OpenStreetMap Overpass API).
  Or go to https://overpass-turbo.eu , run
  `[out:json][timeout:120]; rel["boundary"="administrative"]["admin_level"="10"](10.70,78.55,10.95,78.85); out geom;`
  and Export -> GeoJSON.
* OSM is not the official source. Cross-check the count (65) and names against the Tiruchirappalli City Municipal
  Corporation ward list (https://trichycorporation.gov.in). `python -m src.validation` reports count/ID/geometry problems.

## 2. Earth Engine exports (your account needed) - saved from Google Drive folder `Trichy_Heat_Data`
Authentication: first run opens a browser (`ee.Authenticate()`); in Colab it shows a link to paste a code.
Cloud project: https://console.cloud.google.com -> create project -> enable "Earth Engine API" -> register at
https://code.earthengine.google.com/register (non-commercial/academic).
```
python gee/gee_export.py --project YOUR_PROJECT_ID --what static
python gee/gee_export.py --project YOUR_PROJECT_ID --what daily --start 2016-01-01
```
Then watch https://code.earthengine.google.com/tasks and click RUN on each task if shown.

| Download from Drive | Save as (folder) | Earth Engine source |
|---|---|---|
| `Trichy_LST_Landsat_Summer.tif` | `data/raw/rasters/` | `LANDSAT/LC08/C02/T1_L2` + `LANDSAT/LC09/C02/T1_L2`, band `ST_B10`, 30 m |
| `Trichy_NDVI_Sentinel2.tif` | `data/raw/rasters/` | `COPERNICUS/S2_SR_HARMONIZED`, B8/B4, 10 m |
| `Trichy_Rainfall_CHIRPS.tif` | `data/raw/rasters/` | `UCSB-CHG/CHIRPS/DAILY`, ~5.5 km, mean annual mm |
| `Trichy_Population_WorldPop.tif` | `data/raw/rasters/` | `WorldPop/GP/100m/pop`, 2020, 100 m |
| `ward_daily_lst_aqua_<year>.csv` (all years) | `data/raw/gee/` | `MODIS/061/MYD11A1` LST_Day_1km (13:30 pass) |
| `ward_daily_lst_terra_<year>.csv` | `data/raw/gee/` | `MODIS/061/MOD11A1` (10:30 pass; optional) |
| `ward_ndvi_modis_16day_<year>.csv` | `data/raw/gee/` | `MODIS/061/MOD13Q1` (optional) |
| `ward_daily_chirps_<year>.csv` | `data/raw/gee/` | CHIRPS daily per ward (optional) |

Collection IDs were written from the public Earth Engine catalogue and must be confirmed against
https://developers.google.com/earth-engine/datasets when you run the export (the script fails loudly if one is wrong).

## 3. Weather (no account needed) - `data/raw/weather/`
```
python -m src.data_collection weather-archive --start 2016-01-01
python -m src.data_collection weather-forecast
```
Open-Meteo (https://open-meteo.com): city-centre point, ~10 km grid. `weather_forecast.csv` marks forecast rows
with `is_forecast=True`. (These calls could not be tested from the build sandbox: run once and check the printout.)

## Limitations to quote in your report
* LST is satellite **surface** temperature (clear-sky only) not air temperature.
* MODIS 1 km pixels are shared by neighbouring wards and have cloud gaps (NaN, never filled).
* WorldPop is a modelled 2020 estimate. CHIRPS is ~5 km: too coarse to differ between wards.
