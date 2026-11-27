"""Validation checks. Every check returns PASS / WARN / FAIL with an explanation.

  python -m src.validation          # validates wards + rasters found under data/raw
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from . import config, preprocessing as pp

log = logging.getLogger(__name__)


@dataclass
class Check:
    name: str
    status: str  # PASS | WARN | FAIL
    detail: str


def _c(ok, name, detail_ok, detail_bad, warn=False):
    return Check(name, "PASS" if ok else ("WARN" if warn else "FAIL"), detail_ok if ok else detail_bad)


# ----------------------------------------------------------------- wards --
def validate_wards(gdf: gpd.GeoDataFrame, expected: int = config.EXPECTED_WARDS) -> list[Check]:
    out = []
    out.append(_c(len(gdf) == expected, "ward_count", f"{len(gdf)} wards", f"{len(gdf)} wards, expected {expected}"))
    ids = gdf["ward_id"] if "ward_id" in gdf else pd.Series(dtype=float)
    out.append(_c(ids.notna().all(), "ward_id_present", "all wards have an id", f"{int(ids.isna().sum())} wards lack an id"))
    dup = ids[ids.duplicated()].unique().tolist()
    out.append(_c(not dup, "ward_id_unique", "no duplicate ids", f"duplicate ids: {dup}"))
    exp_ids = set(range(1, expected + 1))
    miss = sorted(exp_ids - set(ids.dropna().astype(int)))
    out.append(_c(not miss, "ward_id_1_to_N", f"ids cover 1..{expected}", f"missing ids: {miss}; extra: {sorted(set(ids.dropna().astype(int)) - exp_ids)}"))
    names = gdf["ward_name"] if "ward_name" in gdf else pd.Series(dtype=str)
    out.append(_c(not names.duplicated().any(), "ward_name_unique", "no duplicate names", f"duplicate names: {names[names.duplicated()].tolist()}"))
    out.append(_c(gdf.crs is not None, "crs_defined", f"CRS = {gdf.crs}", "ward file has no CRS"))
    empty = int((gdf.geometry.isna() | gdf.geometry.is_empty).sum())
    out.append(_c(empty == 0, "no_empty_geometry", "no empty geometries", f"{empty} empty geometries"))
    invalid = int((~gdf.geometry.is_valid).sum())
    out.append(_c(invalid == 0, "valid_geometry", "all geometries valid", f"{invalid} invalid geometries"))
    poly = gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).all()
    out.append(_c(poly, "polygonal", "all Polygon/MultiPolygon", "non-polygon geometry present"))
    if gdf.crs is not None and len(gdf):
        g4326 = gdf.to_crs(config.GEOGRAPHIC_CRS)
        w, s, e, n = config.STUDY_BBOX
        b = g4326.total_bounds
        inside = b[0] >= w and b[1] >= s and b[2] <= e and b[3] <= n
        out.append(_c(inside, "inside_study_bbox", f"bounds {np.round(b, 3).tolist()} inside study box",
                      f"bounds {np.round(b, 3).tolist()} outside {config.STUDY_BBOX}: wrong city or CRS?", warn=True))
        area = gdf.to_crs(config.PROJECTED_CRS).geometry.area / 1e6
        out.append(Check("ward_area_km2", "PASS",
                         f"min {area.min():.3f}, median {area.median():.3f}, max {area.max():.3f}, total {area.sum():.1f} km2"))
        tiny = int((area < 0.05).sum())
        out.append(_c(tiny == 0, "no_tiny_wards", "no ward < 0.05 km2", f"{tiny} wards < 0.05 km2 (sliver polygons?)", warn=True))
        # overlaps (spatial index keeps this fast)
        gp = gdf.to_crs(config.PROJECTED_CRS).reset_index(drop=True)
        sidx = gp.sindex
        n_ov = 0
        for i, geom in enumerate(gp.geometry):
            for j in sidx.query(geom, predicate="intersects"):
                if j <= i:
                    continue
                inter = geom.intersection(gp.geometry[j]).area
                if inter > 0.01 * min(geom.area, gp.geometry[j].area):
                    n_ov += 1
        out.append(_c(n_ov == 0, "no_significant_overlap", "no ward pairs overlap by >1%", f"{n_ov} ward pairs overlap by >1% of the smaller ward", warn=True))
    return out


# --------------------------------------------------------------- rasters --
def validate_raster(path, kind: str, wards: gpd.GeoDataFrame | None = None) -> list[Check]:
    out = []
    p = Path(path)
    if not p.exists():
        return [Check(f"{kind}_exists", "FAIL", f"file not found: {p}")]
    info = pp.inspect_raster(p)
    out.append(Check(f"{kind}_exists", "PASS", f"{p.name}: {info['width']}x{info['height']} px, {info['dtype']}"))
    out.append(_c(info["crs"] is not None, f"{kind}_crs", f"CRS {info['crs']}", "no CRS"))
    out.append(_c(info["nodata"] is not None or info["valid_fraction"] < 1, f"{kind}_nodata_defined",
                  f"nodata={info['nodata']}", "no nodata value defined and no masked pixels", warn=True))
    out.append(_c(info["valid_fraction"] >= 0.95, f"{kind}_valid_fraction",
                  f"{100*info['valid_fraction']:.1f}% valid pixels",
                  f"only {100*info['valid_fraction']:.1f}% valid pixels", warn=info["valid_fraction"] >= 0.5))
    lo, hi = config.VALID_RANGES.get(kind, (-np.inf, np.inf))
    med = info["median"]
    if kind == "lst" and med is not None and med > 200:
        out.append(Check("lst_units", "WARN", f"median {med:.1f} looks like Kelvin; will be converted to deg C"))
        lo, hi = lo + 273.15, hi + 273.15
    in_range = info["min"] is not None and info["min"] >= lo and info["max"] <= hi
    out.append(_c(in_range, f"{kind}_value_range", f"[{info['min']:.4g}, {info['max']:.4g}] within [{lo}, {hi}]",
                  f"[{info['min']}, {info['max']}] outside physically plausible [{lo}, {hi}]"))
    out.append(_c(info["std"] is not None and info["std"] > 0, f"{kind}_not_constant", f"std {info['std']:.4g}", "constant raster"))
    if wards is not None and info["crs"]:
        wb = wards.to_crs(info["crs"]).total_bounds
        rb = info["bounds"]
        covers = wb[0] >= rb[0] and wb[1] >= rb[1] and wb[2] <= rb[2] and wb[3] <= rb[3]
        out.append(_c(covers, f"{kind}_covers_wards", "raster extent covers all wards", "raster does NOT fully cover ward extent"))
        # resolution vs ward size
        res_m = info["res_x"] * 111_320 if info["is_geographic"] else info["res_x"]
        area = wards.to_crs(config.PROJECTED_CRS).geometry.area / 1e6
        med_w = float(np.sqrt(area.median()) * 1000)
        ratio = res_m / med_w
        out.append(_c(ratio <= 0.5, f"{kind}_resolution_vs_ward",
                      f"pixel ~{res_m:.0f} m vs typical ward width ~{med_w:.0f} m",
                      f"pixel ~{res_m:.0f} m is {ratio:.1f}x the typical ward width (~{med_w:.0f} m): "
                      "ward statistics will rest on very few pixels and neighbouring wards share pixels",
                      warn=True))
    return out


# --------------------------------------------------------- feature table --
def validate_feature_table(df: pd.DataFrame, expected: int = config.EXPECTED_WARDS) -> list[Check]:
    out = [_c(len(df) == expected, "table_rows", f"{len(df)} rows", f"{len(df)} rows, expected {expected}"),
           _c(not df["ward_id"].duplicated().any(), "table_unique_ids", "no duplicate ward_id", "duplicate ward_id rows")]
    for col in [c for c in df.columns if c.endswith("_mean") or c == "pop_density_per_km2"]:
        n = int(df[col].isna().sum())
        out.append(_c(n == 0, f"missing_{col}", "no missing values", f"{n}/{len(df)} wards missing", warn=n < len(df) / 2))
    for kind in ("lst", "ndvi", "rain", "pop"):
        m = f"{kind}_method"
        if m in df:
            vc = df[m].value_counts().to_dict()
            fb = sum(v for k, v in vc.items() if k != "centre")
            out.append(Check(f"{kind}_zonal_method", "PASS" if fb == 0 else "WARN", f"methods used: {vc}"))
    lo, hi = config.VALID_RANGES["lst"]
    if "lst_mean" in df:
        ok = df["lst_mean"].dropna().between(lo, hi).all()
        out.append(_c(ok, "lst_units_range", "ward LST means within deg C range", "ward LST means outside deg C range (units?)"))
    return out


# ---------------------------------------------------------------- report --
def summarize(checks: list[Check]) -> dict:
    s = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for c in checks:
        s[c.status] += 1
    return s


def write_report(checks: list[Check], out_dir=None, stem: str = "validation_report") -> Path:
    out_dir = Path(out_dir or config.RESULTS_VALIDATION)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}.json").write_text(json.dumps({"summary": summarize(checks),
                                                       "checks": [asdict(c) for c in checks]}, indent=2))
    icon = {"PASS": "OK  ", "WARN": "WARN", "FAIL": "FAIL"}
    lines = ["# Validation report", "", f"Summary: {summarize(checks)}", ""]
    lines += [f"- [{icon[c.status]}] **{c.name}**: {c.detail}" for c in checks]
    md = out_dir / f"{stem}.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    return md


def validate_all(ward_path=None, raster_paths: dict | None = None, out_dir=None) -> list[Check]:
    checks: list[Check] = []
    wp = Path(ward_path or config.WARD_FILE)
    wards = None
    if wp.exists():
        wards = gpd.read_file(wp)
        checks += validate_wards(wards)
    else:
        checks.append(Check("ward_file", "FAIL", f"{wp} not found (see data/README.md)"))
    raster_paths = raster_paths if raster_paths is not None else config.resolve_rasters()
    for kind in ("lst", "ndvi", "rain", "pop"):
        if kind in raster_paths:
            checks += validate_raster(raster_paths[kind], kind, wards)
        else:
            checks.append(Check(f"{kind}_exists", "FAIL", f"no {kind} raster found in {config.RAW_RASTERS}"))
    write_report(checks, out_dir)
    return checks


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    checks = validate_all()
    for c in checks:
        print(f"[{c.status}] {c.name}: {c.detail}")
    print(summarize(checks))


if __name__ == "__main__":
    main()
