"""Run the project stage by stage (or all at once).

  python -m src.pipeline validate            # ward + raster checks -> results/validation/
  python -m src.pipeline features            # zonal statistics -> data/processed/ward_features.csv
  python -m src.pipeline hsi                 # HSI, risk classes, maps, sensitivity
  python -m src.pipeline spatial-model       # driver analysis (spatial cross-validation)
  python -m src.pipeline forecast-train      # needs GEE daily CSVs + weather archive
  python -m src.pipeline forecast            # needs weather forecast CSV
  python -m src.pipeline all

Every run writes results/RUN_METADATA.json (input file hashes, versions, data_origin). The dashboard
shows a warning banner whenever data_origin is not "real".
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import sys

import geopandas as gpd
import pandas as pd

from . import config, feature_extraction as fe, forecasting as fc, heat_stress_index as hsi
from . import model_training as mt, validation as val, visualization as viz

log = logging.getLogger("pipeline")


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def write_metadata(stage: str, data_origin: str, extra: dict | None = None):
    path = config.RUN_METADATA_JSON
    meta = json.loads(path.read_text()) if path.exists() else {"stages": {}}
    inputs = {k: {"file": p.name, "sha256_16": _sha(p)} for k, p in config.resolve_rasters().items()}
    if config.WARD_FILE.exists():
        inputs["wards"] = {"file": config.WARD_FILE.name, "sha256_16": _sha(config.WARD_FILE)}
    meta["data_origin"] = data_origin
    meta["stages"][stage] = {"run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **(extra or {})}
    meta["inputs"] = inputs
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, default=str))


# ------------------------------------------------------------------ stages --
def stage_validate(origin):
    checks = val.validate_all()
    s = val.summarize(checks)
    for c in checks:
        if c.status != "PASS":
            log.warning("[%s] %s: %s", c.status, c.name, c.detail)
    write_metadata("validate", origin, {"summary": s})
    return s["FAIL"] == 0


def stage_features(origin):
    wards = fe.load_wards()
    raster_paths = config.resolve_rasters()
    table = fe.build_ward_features(wards, raster_paths)
    c = wards.to_crs(config.GEOGRAPHIC_CRS).geometry.centroid
    cen = pd.DataFrame({"ward_id": wards["ward_id"].astype(int), "cx": c.x.values, "cy": c.y.values})
    table = table.merge(cen, on="ward_id")
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.WARD_FEATURES_CSV, index=False)
    checks = val.validate_feature_table(table)
    val.write_report(checks, stem="feature_table_report")
    for ch in checks:
        if ch.status != "PASS":
            log.warning("[%s] %s: %s", ch.status, ch.name, ch.detail)
    write_metadata("features", origin, {"rows": len(table)})
    return table


def stage_hsi(origin, weight_method="ahp", threshold_method="quantile"):
    table = pd.read_csv(config.WARD_FEATURES_CSV)
    out, ref, dist = hsi.run_spatial_hsi(table, weight_method, threshold_method)
    ref.save(config.HSI_REFERENCE_JSON)
    out.to_csv(config.WARD_HSI_CSV, index=False)
    sens = hsi.sensitivity_analysis(table)
    sens.to_csv(config.RESULTS / "hsi_weight_sensitivity.csv", index=False)
    (config.RESULTS / "hsi_distribution.json").write_text(json.dumps(
        {**dist, "weights": ref.weights, "dropped_factors": ref.dropped, "thresholds": ref.thresholds}, indent=2))
    if not dist["all_classes_used"]:
        log.warning("Not every risk class is populated: %s", dist["counts"])
    wards = fe.load_wards().merge(out.drop(columns=["ward_name", "area_km2"], errors="ignore"), on="ward_id")
    M = config.RESULTS_MAPS
    viz.choropleth(wards, "ward_id", "Tiruchirappalli ward boundaries", M / "01_ward_boundaries.png", cmap="Pastel1", annotate_ids=True)
    for col, ttl, cm, lab in [("lst_mean", "Ward mean land surface temperature", "YlOrRd", "LST (deg C)"),
                              ("ndvi_mean", "Ward mean NDVI", "YlGn", "NDVI"),
                              ("rain_mean", "Ward mean rainfall", "Blues", "Rainfall (mm)"),
                              ("pop_density_per_km2", "Ward population density", "Purples", "persons / km2"),
                              ("hsi", "Heat Stress Index (0-1, relative)", "inferno_r", "HSI")]:
        if col in wards and wards[col].notna().any():
            viz.choropleth(wards, col, ttl, M / f"map_{col}.png", cmap=cm, label=lab)
    viz.choropleth(wards, "risk_category", "Heat-risk classification", M / "map_risk_category.png", categorical=True)
    write_metadata("hsi", origin, {"weights": ref.weights, "distribution": dist["counts"]})
    return out, ref, dist


def stage_spatial_model(origin):
    t = pd.read_csv(config.WARD_FEATURES_CSV)
    r = mt.spatial_driver_analysis(t)
    r["comparison"].to_csv(config.RESULTS / "spatial_model_comparison.csv", index=False)
    r["importance"].to_csv(config.RESULTS / "spatial_feature_importance.csv", index=False)
    r["oof"].to_csv(config.RESULTS / "spatial_oof_predictions.csv", index=False)
    G = config.RESULTS_GRAPHS
    viz.model_comparison_plot(r["comparison"].rename(columns={"MAE": "MAE", "RMSE": "RMSE"}).set_index("model")[["MAE", "RMSE"]].reset_index(),
                              G / "spatial_model_comparison.png")
    viz.actual_vs_predicted(r["oof"]["actual"], r["oof"]["predicted"], G / "spatial_actual_vs_predicted.png",
                            f"Ward {r['target']}: spatial-CV actual vs predicted ({r['best']})")
    viz.residual_plot(r["oof"]["actual"], r["oof"]["predicted"], G / "spatial_residuals.png")
    viz.importance_plot(r["importance"], G / "spatial_feature_importance.png")
    write_metadata("spatial-model", origin, {"best": r["best"]})
    return r


def _panel():
    feats = pd.read_csv(config.WARD_FEATURES_CSV)
    lst = fc.load_gee_daily_lst()
    wx = fc.load_weather()
    return fc.build_panel(lst, wx, feats)


def stage_forecast_train(origin):
    panel = _panel()
    res = fc.train_and_compare(panel)
    G = config.RESULTS_GRAPHS
    cmp_ = res["comparison"]
    viz.model_comparison_plot(cmp_[["model", "val_MAE", "test_MAE"]], G / "forecast_model_comparison.png")
    tp = res["test_pred"]
    viz.actual_vs_predicted(tp["y"], tp["predicted"], G / "forecast_actual_vs_predicted.png",
                            f"Test set: actual vs predicted LST ({res['best']})")
    viz.residual_plot(tp["y"], tp["predicted"], G / "forecast_residuals.png")
    viz.importance_plot(res["importance"], G / "forecast_feature_importance.png")
    ref = fc.fit_daily_reference(panel)
    ref.save(config.DATA_PROCESSED / "hsi_reference_daily.json")
    hist = hsi.apply_reference(panel[panel["lst_c"].notna() & ~panel["is_forecast"].fillna(False).astype(bool)].copy(), ref)
    keep = ["ward_id", "ward_name", "date", "lst_c", "ndvi_mean", "pop_density_per_km2", "rain_ant_7d", "tmax", "hsi", "risk_category"]
    hist[[c for c in keep if c in hist]].to_csv(config.DAILY_PANEL_CSV, index=False)
    write_metadata("forecast-train", origin, {"best": res["best"], "split": {k: [str(a) for a in v] for k, v in res["split"].items()}})
    return res


def stage_forecast(origin):
    import joblib
    bundle = joblib.load(config.MODELS / "forecast_model.joblib")
    panel = _panel()
    ref = hsi.HSIReference.load(config.DATA_PROCESSED / "hsi_reference_daily.json")
    out = fc.forecast_next_days(bundle, panel, ref, data_origin=origin)
    viz.forecast_plot(out, config.RESULTS_GRAPHS / "forecast_seven_day.png")
    write_metadata("forecast", origin, {"origin_date": str(out["forecast_origin_date"].iloc[0]), "rows": len(out)})
    return out


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["validate", "features", "hsi", "spatial-model", "forecast-train", "forecast", "all"])
    ap.add_argument("--data-origin", default="real", choices=["real", "test_fixture"])
    ap.add_argument("--weights", default="ahp", choices=["ahp", "equal", "entropy"])
    ap.add_argument("--thresholds", default="quantile", choices=["quantile", "natural"])
    a = ap.parse_args(argv)
    o = a.data_origin
    if a.stage in ("validate", "all"):
        if not stage_validate(o) and a.stage == "all":
            log.error("Validation has FAIL items; fix them first (see results/validation/validation_report.md)")
            return 1
    if a.stage in ("features", "all"):
        stage_features(o)
    if a.stage in ("hsi", "all"):
        stage_hsi(o, a.weights, a.thresholds)
    if a.stage in ("spatial-model", "all"):
        stage_spatial_model(o)
    if a.stage in ("forecast-train", "all"):
        try:
            stage_forecast_train(o)
        except FileNotFoundError as e:
            if a.stage == "all":
                log.warning("Skipping forecasting: %s", e)
                return 0
            raise
    if a.stage in ("forecast", "all"):
        try:
            stage_forecast(o)
        except FileNotFoundError as e:
            if a.stage == "all":
                log.warning("Skipping forecast: %s", e)
                return 0
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
