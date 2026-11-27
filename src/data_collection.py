"""Obtain ward boundaries and weather data.

Satellite rasters/time series come from Google Earth Engine: see gee/gee_export.py.

CLI examples
------------
  python -m src.data_collection wards-standardize --input data/raw/boundaries/export.json
  python -m src.data_collection wards-overpass            # needs internet (OpenStreetMap)
  python -m src.data_collection weather-archive --start 2016-01-01 --end 2026-11-15
  python -m src.data_collection weather-forecast
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import linemerge, polygonize, unary_union
from shapely.validation import make_valid

from . import config

log = logging.getLogger(__name__)
OVERPASS_URLS = ["https://overpass-api.de/api/interpreter",
                 "https://overpass.kumi.systems/api/interpreter"]


# --------------------------------------------------------------- wards ----
def _ward_number(name: str):
    m = re.search(r"(\d+)", str(name))
    return int(m.group(1)) if m else None


def standardize_wards(input_path, output_path=None, name_col: str | None = None) -> gpd.GeoDataFrame:
    """Read any ward GeoJSON/Shapefile and write a clean, standard file.

    Output columns: ward_id (int), ward_name (str), geometry (EPSG:4326, valid polygons).
    The ward number is taken from the name (e.g. "Ward 12" -> 12). Nothing is invented:
    if a number cannot be found the row keeps ward_id = NaN and validation will fail loudly.
    """
    gdf = gpd.read_file(input_path)
    if gdf.crs is None:
        log.warning("Ward file has no CRS; assuming EPSG:4326 (GeoJSON default)")
        gdf = gdf.set_crs(config.GEOGRAPHIC_CRS)
    gdf = gdf.to_crs(config.GEOGRAPHIC_CRS)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if name_col is None:
        for c in ("name", "Name", "ward_name", "WARD_NAME", "ward", "Ward", "NAME"):
            if c in gdf.columns:
                name_col = c
                break
    if name_col is None:
        raise ValueError(f"No name column found. Columns: {list(gdf.columns)}. Pass name_col=...")
    out = gpd.GeoDataFrame({
        "ward_name": gdf[name_col].astype(str).str.strip().values,
        "ward_id": [_ward_number(n) for n in gdf[name_col]],
        "geometry": gdf.geometry.apply(lambda g: make_valid(g)).values,
    }, crs=config.GEOGRAPHIC_CRS)
    # make_valid can return collections; keep polygonal parts only
    def _poly(g):
        if g.geom_type in ("Polygon", "MultiPolygon"):
            return g
        parts = [p for p in getattr(g, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
        return unary_union(parts) if parts else g
    out["geometry"] = out.geometry.apply(_poly)
    out = out.sort_values("ward_id").reset_index(drop=True)
    out["ward_id"] = out["ward_id"].astype("Int64")
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_file(output_path, driver="GeoJSON")
        log.info("Wrote %d wards -> %s", len(out), output_path)
    return out


def _relation_to_polygon(rel: dict):
    """Build a (Multi)Polygon from an Overpass 'out geom' relation (outer ways only)."""
    lines = []
    for m in rel.get("members", []):
        if m.get("type") == "way" and m.get("role") in ("outer", "") and "geometry" in m:
            pts = [(p["lon"], p["lat"]) for p in m["geometry"]]
            if len(pts) >= 2:
                lines.append(pts)
    if not lines:
        return None
    from shapely.geometry import LineString
    merged = linemerge([LineString(l) for l in lines])
    polys = list(polygonize(merged))
    if not polys:
        return None
    return unary_union(polys)


def overpass_json_to_wards(data: dict) -> gpd.GeoDataFrame:
    rows = []
    for el in data.get("elements", []):
        if el.get("type") != "relation":
            continue
        geom = _relation_to_polygon(el)
        if geom is None:
            continue
        rows.append({"ward_name": el.get("tags", {}).get("name", f"relation_{el['id']}"),
                     "osm_id": el["id"], "geometry": geom})
    gdf = gpd.GeoDataFrame(rows, crs=config.GEOGRAPHIC_CRS)
    gdf["ward_id"] = gdf["ward_name"].apply(_ward_number)
    return gdf


def fetch_wards_overpass(output_path=None) -> gpd.GeoDataFrame:
    """Download admin_level=10 relations inside the study bbox from OpenStreetMap.

    Result is NOT guaranteed to be exactly the 65 official wards: run validation and
    compare with the Tiruchirappalli City Municipal Corporation ward list.
    """
    w, s, e, n = config.STUDY_BBOX
    query = (f'[out:json][timeout:180];'
             f'rel["boundary"="administrative"]["admin_level"="10"]({s},{w},{n},{e});out geom;')
    last = None
    for url in OVERPASS_URLS:
        try:
            r = requests.post(url, data={"data": query}, timeout=200)
            r.raise_for_status()
            gdf = overpass_json_to_wards(r.json())
            break
        except Exception as exc:  # try next mirror
            last = exc
    else:
        raise RuntimeError(f"Overpass request failed on all mirrors: {last}")
    output_path = output_path or config.WARD_FILE
    tmp = Path(output_path).with_suffix(".raw.geojson")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(tmp, driver="GeoJSON")
    return standardize_wards(tmp, output_path)


# ------------------------------------------------------------- weather ----
def _daily_json_to_df(js: dict, source: str) -> pd.DataFrame:
    if "daily" not in js:
        raise ValueError(f"Unexpected Open-Meteo response: {str(js)[:200]}")
    df = pd.DataFrame(js["daily"]).rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df["source"] = source
    return df


def fetch_weather_archive(start: str, end: str, out_path=None) -> pd.DataFrame:
    """Historical daily weather (ERA5-based reanalysis via Open-Meteo), city centre point.

    This is a ~10 km grid: it is a CITY-scale driver, identical for every ward.
    """
    params = {"latitude": config.CITY_CENTRE_LAT, "longitude": config.CITY_CENTRE_LON,
              "start_date": start, "end_date": end, "timezone": "Asia/Kolkata",
              "daily": ",".join(config.WEATHER_DAILY_VARS)}
    r = requests.get(config.OPEN_METEO_ARCHIVE, params=params, timeout=120)
    r.raise_for_status()
    df = _daily_json_to_df(r.json(), "archive")
    df["is_forecast"] = False
    if out_path is None:
        out_path = config.RAW_WEATHER / "weather_archive.csv"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def fetch_weather_forecast(out_path=None, past_days: int = 14) -> pd.DataFrame:
    """Next 7 days of forecast weather (+ recent past days) from Open-Meteo.

    Rows with date >= today (Asia/Kolkata) are FORECASTS (is_forecast=True); earlier rows are
    model analysis of the recent past. Forecast inputs are kept clearly separate from
    historical observations.
    """
    params = {"latitude": config.CITY_CENTRE_LAT, "longitude": config.CITY_CENTRE_LON,
              "timezone": "Asia/Kolkata", "forecast_days": config.FORECAST_HORIZON,
              "past_days": past_days, "daily": ",".join(config.WEATHER_DAILY_VARS)}
    r = requests.get(config.OPEN_METEO_FORECAST, params=params, timeout=60)
    r.raise_for_status()
    df = _daily_json_to_df(r.json(), "forecast_api")
    today = pd.Timestamp(dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).date())
    df["is_forecast"] = df["date"] >= today
    df["retrieved_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    if out_path is None:
        out_path = config.RAW_WEATHER / "weather_forecast.csv"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


# ----------------------------------------------------------------- CLI ----
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("wards-standardize")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=str(config.WARD_FILE))
    p.add_argument("--name-col", default=None)
    sub.add_parser("wards-overpass")
    p = sub.add_parser("weather-archive")
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default=(dt.date.today() - dt.timedelta(days=6)).isoformat())
    sub.add_parser("weather-forecast")
    a = ap.parse_args(argv)
    if a.cmd == "wards-standardize":
        g = standardize_wards(a.input, a.output, a.name_col)
        print(f"{len(g)} wards written to {a.output}")
    elif a.cmd == "wards-overpass":
        g = fetch_wards_overpass()
        print(f"{len(g)} wards written to {config.WARD_FILE} (expected {config.EXPECTED_WARDS})")
    elif a.cmd == "weather-archive":
        df = fetch_weather_archive(a.start, a.end)
        print(f"{len(df)} daily rows ({df['date'].min().date()} .. {df['date'].max().date()})")
    elif a.cmd == "weather-forecast":
        df = fetch_weather_forecast()
        print(df.tail(config.FORECAST_HORIZON).to_string(index=False))


if __name__ == "__main__":
    main()
