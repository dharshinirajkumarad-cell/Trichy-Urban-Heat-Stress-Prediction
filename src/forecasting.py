"""Seven-day ward-wise forecasting of daily land surface temperature -> daily HSI.

Method (one pooled "direct, stacked-horizon" model)
---------------------------------------------------
Target   : ward LST on day t+h (satellite observation, deg C), h = 1..7.
Features : known at forecast origin t
             * recent LST history per ward (last observed value, days since observed,
               7/30-day rolling mean, 14-day std)  -- gaps stay gaps, never interpolated
             * city-scale weather at t (tmax, rain) and rain over the last 7 days
             * city-scale weather for the TARGET day t+h (forecast covariates)
             * static ward traits (NDVI, population density, ward LST offset)
             * horizon h and day-of-year (sin/cos)
Split    : strictly chronological (train | gap | validation | gap | test) with a 7-day gap so that
           no target window overlaps another split. Imputers/scalers are fitted on train only.
Baselines: persistence (last observed LST) and ward-by-month climatology from the training data.
           A model is only considered useful if it beats them (skill score > 0).
Honest limits (also printed in the outputs):
  * Weather covariates are city-scale (~10 km grid): ward differences come from static traits and
    LST history, not from ward-specific weather.
  * Training uses reanalysis "actual" weather at t+h while real forecasts contain errors
    ("perfect prognosis" assumption) -> real-world accuracy will be somewhat lower than the test score.
  * MODIS LST has cloud gaps; neighbouring wards share 1 km pixels.
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from . import config, heat_stress_index as hsi_mod
from .model_training import metrics

log = logging.getLogger(__name__)

WEATHER_RENAME = {"temperature_2m_max": "tmax", "temperature_2m_min": "tmin", "precipitation_sum": "precip",
                  "shortwave_radiation_sum": "rad", "wind_speed_10m_max": "wind", "apparent_temperature_max": "app_tmax"}
FEATURES = ["h", "lst_last", "days_since_obs", "lst_mean_7", "lst_mean_30", "lst_std_14",
            "tmax_t", "precip_t", "precip_sum_7", "tmax_f", "tmin_f", "precip_f", "rad_f", "wind_f",
            "doy_sin", "doy_cos", "ndvi_mean", "pop_density_per_km2", "ward_lst_offset"]


# ------------------------------------------------------------------ I/O ---
def load_gee_daily_lst(folder=None, sensor: str = "aqua") -> pd.DataFrame:
    """Read ward_daily_lst_<sensor>_<year>.csv files exported by gee/gee_export.py."""
    folder = Path(folder or config.RAW_GEE)
    files = sorted(folder.glob(f"ward_daily_lst_{sensor}_*.csv"))
    if not files:
        raise FileNotFoundError(f"No ward_daily_lst_{sensor}_*.csv in {folder}. Run gee/gee_export.py --what daily")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["lst_c"] = pd.to_numeric(df["lst_c"], errors="coerce")
    df.loc[(df.get("pixel_count", 1) == 0), "lst_c"] = np.nan
    lo, hi = config.VALID_RANGES["lst"]
    df.loc[~df["lst_c"].between(lo, hi), "lst_c"] = np.nan  # flagged as missing, not replaced
    return df.drop_duplicates(["ward_id", "date"]).sort_values(["ward_id", "date"]).reset_index(drop=True)


def load_weather(archive_csv=None, forecast_csv=None) -> pd.DataFrame:
    """Archive (historical) + forecast file merged by date. Column is_forecast marks forecast rows."""
    arch = pd.read_csv(archive_csv or config.RAW_WEATHER / "weather_archive.csv", parse_dates=["date"])
    arch["is_forecast"] = False
    parts = [arch]
    fpath = Path(forecast_csv or config.RAW_WEATHER / "weather_forecast.csv")
    if fpath.exists():
        f = pd.read_csv(fpath, parse_dates=["date"])
        f = f[f["date"] > arch["date"].max()]  # archive wins where both exist
        parts.append(f)
    w = pd.concat(parts, ignore_index=True).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    w = w.rename(columns=WEATHER_RENAME)
    w["precip"] = w["precip"].astype(float)
    w["rain_ant_7d"] = w["precip"].rolling(7, min_periods=3).sum()
    return w


# ------------------------------------------------------------- features ---
def _ward_series_features(s: pd.Series) -> pd.DataFrame:
    n = len(s)
    obs_idx = pd.Series(np.where(s.notna().values, np.arange(n), np.nan), index=s.index).ffill()
    return pd.DataFrame({
        "lst_c": s.values,
        "lst_last": s.ffill().values,
        "days_since_obs": (np.arange(n) - obs_idx.values),
        "lst_mean_7": s.rolling(7, min_periods=1).mean().values,
        "lst_mean_30": s.rolling(30, min_periods=3).mean().values,
        "lst_std_14": s.rolling(14, min_periods=3).std().values,
    }, index=s.index)


def build_panel(lst_long: pd.DataFrame, weather: pd.DataFrame, ward_static: pd.DataFrame) -> pd.DataFrame:
    """Complete ward x date grid with LST history features, weather and static traits.

    Dates run from the first LST observation to the last weather date. LST gaps stay NaN.
    """
    dates = pd.date_range(lst_long["date"].min(), weather["date"].max(), freq="D")
    wide = lst_long.pivot(index="date", columns="ward_id", values="lst_c").reindex(dates)
    parts = []
    for wid in wide.columns:
        f = _ward_series_features(wide[wid])
        f["ward_id"] = wid
        f["date"] = dates
        parts.append(f)
    panel = pd.concat(parts, ignore_index=True)
    w = weather[["date", "tmax", "tmin", "precip", "rad", "wind", "rain_ant_7d", "is_forecast"]].copy()
    panel = panel.merge(w, on="date", how="left")
    panel["precip_sum_7"] = panel["rain_ant_7d"]
    keep = [c for c in ["ward_id", "ward_name", "ndvi_mean", "pop_density_per_km2"] if c in ward_static]
    panel = panel.merge(ward_static[keep], on="ward_id", how="left")
    return panel.sort_values(["ward_id", "date"]).reset_index(drop=True)


def ward_offsets(panel: pd.DataFrame, train_end: pd.Timestamp) -> pd.Series:
    """Ward mean LST minus city mean, using TRAINING dates only (no leakage from later data)."""
    tr = panel[(panel["date"] <= train_end) & panel["lst_c"].notna()]
    city = tr.groupby("date")["lst_c"].transform("mean")
    return (tr["lst_c"] - city).groupby(tr["ward_id"]).mean().rename("ward_lst_offset")


def make_supervised(panel: pd.DataFrame, offsets: pd.Series, horizon: int = config.FORECAST_HORIZON,
                    origins: pd.DatetimeIndex | None = None, require_target: bool = True) -> pd.DataFrame:
    """Stack horizons 1..H: one row per (ward, origin date, h)."""
    p = panel.merge(offsets, left_on="ward_id", right_index=True, how="left")
    p["doy_origin"] = p["date"].dt.day_of_year
    out = []
    g = p.groupby("ward_id", sort=False)
    for h in range(1, horizon + 1):
        fut = g[["lst_c", "tmax", "tmin", "precip", "rad", "wind"]].shift(-h)
        d = p[["ward_id", "date", "lst_last", "days_since_obs", "lst_mean_7", "lst_mean_30", "lst_std_14",
               "ndvi_mean", "pop_density_per_km2", "ward_lst_offset"]].copy()
        d["tmax_t"], d["precip_t"], d["precip_sum_7"] = p["tmax"], p["precip"], p["precip_sum_7"]
        d["h"] = h
        d["target_date"] = d["date"] + pd.Timedelta(days=h)
        d["tmax_f"], d["tmin_f"], d["precip_f"], d["rad_f"], d["wind_f"] = fut["tmax"], fut["tmin"], fut["precip"], fut["rad"], fut["wind"]
        doy = d["target_date"].dt.day_of_year
        d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        d["y"] = fut["lst_c"]
        out.append(d)
    sup = pd.concat(out, ignore_index=True)
    if origins is not None:
        sup = sup[sup["date"].isin(origins)]
    if require_target:
        sup = sup[sup["y"].notna() & sup["lst_last"].notna()]
    return sup.reset_index(drop=True)


def chronological_split(dates: pd.DatetimeIndex, fractions=(0.70, 0.15, 0.15), gap_days: int = config.FORECAST_HORIZON):
    """Origin-date based split with a purge gap. Returns (train_dates, val_dates, test_dates)."""
    d = pd.DatetimeIndex(sorted(pd.unique(dates)))
    n = len(d)
    i1, i2 = int(n * fractions[0]), int(n * (fractions[0] + fractions[1]))
    tr = d[:i1]
    va = d[(i1 + gap_days):i2]
    te = d[(i2 + gap_days):]
    return tr, va, te


# --------------------------------------------------------------- models ---
def forecast_models(random_state: int = config.RANDOM_STATE) -> dict:
    imp = lambda: SimpleImputer(strategy="median", add_indicator=False)
    models = {
        "Ridge(linear)": make_pipeline(imp(), StandardScaler(), Ridge(alpha=1.0)),
        "DecisionTree": make_pipeline(imp(), DecisionTreeRegressor(max_depth=8, min_samples_leaf=50, random_state=random_state)),
        "RandomForest": make_pipeline(imp(), RandomForestRegressor(n_estimators=120, min_samples_leaf=20, max_features=0.5, random_state=random_state, n_jobs=-1)),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_depth=6, min_samples_leaf=50, random_state=random_state),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.06, subsample=0.8, random_state=random_state, n_jobs=-1)
    except Exception:
        pass
    return models


def _baselines(sup: pd.DataFrame, train_sup: pd.DataFrame) -> pd.DataFrame:
    """Persistence + ward-by-month climatology predictions aligned to `sup` rows."""
    clim = train_sup.assign(m=train_sup["target_date"].dt.month).groupby(["ward_id", "m"])["y"].mean().rename("clim")
    s = sup.assign(m=sup["target_date"].dt.month).merge(clim, left_on=["ward_id", "m"], right_index=True, how="left")
    return pd.DataFrame({"persistence": sup["lst_last"].values, "climatology": s["clim"].values}, index=sup.index)


def train_and_compare(panel: pd.DataFrame, max_train_rows: int = 250_000, models_dir=None, results_dir=None,
                      horizon: int = config.FORECAST_HORIZON) -> dict:
    """Full chronological experiment. Returns dict with metrics tables and the best-model bundle."""
    models_dir = Path(models_dir or config.MODELS)
    results_dir = Path(results_dir or config.RESULTS)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    hist = panel[~panel["is_forecast"].fillna(False).astype(bool)]
    obs_dates = hist.loc[hist["lst_c"].notna(), "date"]
    origins = pd.DatetimeIndex(sorted(hist["date"].unique()))
    origins = origins[(origins >= obs_dates.min()) & (origins <= obs_dates.max() - pd.Timedelta(days=1))]
    tr_d, va_d, te_d = chronological_split(origins)
    if min(len(tr_d), len(va_d), len(te_d)) < 30:
        raise ValueError(f"Too little history for a chronological split (train/val/test days = {len(tr_d)}/{len(va_d)}/{len(te_d)}). "
                         "Export at least ~4 years of daily MODIS LST.")
    offsets = ward_offsets(hist, tr_d.max())
    sup = make_supervised(hist, offsets, horizon, origins)
    tr = sup[sup["date"].isin(tr_d)]
    va = sup[sup["date"].isin(va_d)]
    te = sup[sup["date"].isin(te_d)]
    log.info("rows train/val/test = %d/%d/%d", len(tr), len(va), len(te))
    tr_fit = tr.sample(min(max_train_rows, len(tr)), random_state=config.RANDOM_STATE)

    rows, preds_test = [], {}
    fitted = {}
    for name, m in forecast_models().items():
        m.fit(tr_fit[FEATURES].astype(float), tr_fit["y"])
        fitted[name] = m
        pv, pt = m.predict(va[FEATURES].astype(float)), m.predict(te[FEATURES].astype(float))
        preds_test[name] = pt
        rows.append({"model": name, **{f"val_{k}": v for k, v in metrics(va["y"], pv).items() if k != "n"},
                     **{f"test_{k}": v for k, v in metrics(te["y"], pt).items()}})
    base_va, base_te = _baselines(va, tr), _baselines(te, tr)
    for b in ("persistence", "climatology"):
        mv, mt = metrics(va["y"], base_va[b]), metrics(te["y"], base_te[b])
        rows.append({"model": f"baseline_{b}", **{f"val_{k}": v for k, v in mv.items() if k != "n"},
                     **{f"test_{k}": v for k, v in mt.items()}})
        preds_test[f"baseline_{b}"] = base_te[b].values
    comp = pd.DataFrame(rows)
    ml = comp[~comp["model"].str.startswith("baseline_")]
    best = ml.sort_values("val_MAE").iloc[0]["model"]  # selected on VALIDATION only
    best_base_mae = comp[comp["model"].str.startswith("baseline_")]["test_MAE"].min()
    comp["test_skill_vs_best_baseline"] = 1 - comp["test_MAE"] / best_base_mae
    comp = comp.sort_values("val_MAE").reset_index(drop=True)

    # per-horizon test error: model vs baselines
    hrows = []
    for h in range(1, horizon + 1):
        mk = (te["h"] == h).values
        r = {"h": h, "n": int(mk.sum())}
        r["MAE_model"] = metrics(te["y"][mk], preds_test[best][mk])["MAE"]
        r["MAE_persistence"] = metrics(te["y"][mk], base_te["persistence"][mk])["MAE"]
        r["MAE_climatology"] = metrics(te["y"][mk], base_te["climatology"][mk])["MAE"]
        hrows.append(r)
    horizon_df = pd.DataFrame(hrows)

    # permutation importance on a test subsample (model never saw test)
    sub = te.sample(min(15_000, len(te)), random_state=config.RANDOM_STATE)
    pi = permutation_importance(fitted[best], sub[FEATURES].astype(float), sub["y"], n_repeats=5,
                                random_state=config.RANDOM_STATE, scoring="neg_mean_absolute_error")
    importance = pd.DataFrame({"feature": FEATURES, "importance_MAE_increase": pi.importances_mean}).sort_values(
        "importance_MAE_increase", ascending=False).reset_index(drop=True)

    test_pred = te[["ward_id", "date", "target_date", "h", "y"]].copy()
    test_pred["predicted"] = preds_test[best]
    test_pred["residual"] = test_pred["y"] - test_pred["predicted"]

    bundle = {"model": fitted[best], "name": best, "features": FEATURES, "offsets": offsets,
              "train_end": tr_d.max(), "val_range": (va_d.min(), va_d.max()), "test_range": (te_d.min(), te_d.max()),
              "horizon": horizon}
    joblib.dump(bundle, models_dir / "forecast_model.joblib")
    comp.to_csv(results_dir / "forecast_model_comparison.csv", index=False)
    horizon_df.to_csv(results_dir / "forecast_horizon_metrics.csv", index=False)
    importance.to_csv(results_dir / "forecast_feature_importance.csv", index=False)
    test_pred.to_csv(results_dir / "forecast_test_predictions.csv", index=False)
    return {"comparison": comp, "horizon": horizon_df, "importance": importance, "test_pred": test_pred,
            "best": best, "bundle": bundle, "split": {"train": (tr_d.min(), tr_d.max()), "val": (va_d.min(), va_d.max()),
                                                       "test": (te_d.min(), te_d.max())}}


# ------------------------------------------------------- daily HSI ref -----
def fit_daily_reference(panel: pd.DataFrame, quantiles=(0.50, 0.75, 0.90)) -> hsi_mod.HSIReference:
    """HSI normalisation/weights/thresholds from OBSERVED historical ward-days.

    Thresholds are quantiles of the historical ward-day HSI, so a daily 'Severe' means
    'among the hottest 10 % of ward-days in the record' (relative, not a medical threshold).
    """
    hist = panel[(~panel["is_forecast"].fillna(False).astype(bool)) & panel["lst_c"].notna()].copy()
    return hsi_mod.fit_reference(hist, hsi_mod.COLUMNS_DAILY, "ahp", "quantile", min_cv={}, quantiles=quantiles)


# ---------------------------------------------------------------- forecast --
def forecast_next_days(bundle: dict, panel: pd.DataFrame, ref: hsi_mod.HSIReference,
                       data_origin: str = "real", out_csv=None) -> pd.DataFrame:
    """Forecast LST and HSI for the 7 days after the last non-forecast weather date."""
    H = bundle["horizon"]
    is_f = panel["is_forecast"].fillna(False).astype(bool)
    origin = panel.loc[~is_f, "date"].max()
    fdates = [origin + pd.Timedelta(days=h) for h in range(1, H + 1)]
    wx = panel[panel["ward_id"] == panel["ward_id"].iloc[0]].set_index("date")
    missing = [d for d in fdates if d not in wx.index or wx.loc[d, ["tmax", "precip"]].isna().any()]
    if missing:
        raise ValueError(f"Forecast weather missing for {[str(d.date()) for d in missing]}; run "
                         "python -m src.data_collection weather-forecast")
    sup = make_supervised(panel, bundle["offsets"], H, origins=pd.DatetimeIndex([origin]), require_target=False)
    sup = sup[sup["lst_last"].notna()].copy()
    sup["predicted_lst_c"] = bundle["model"].predict(sup[bundle["features"]].astype(float))
    sup["forecast_date"] = sup["target_date"]
    rain = wx["rain_ant_7d"]
    sup["rain_ant_7d"] = sup["forecast_date"].map(rain)
    names = panel[["ward_id", "ward_name"]].drop_duplicates() if "ward_name" in panel else None
    out = sup.rename(columns={"h": "horizon_day"})
    out["lst_c"] = out["predicted_lst_c"]
    out = hsi_mod.apply_reference(out, ref)
    out = out.rename(columns={"hsi": "predicted_hsi", "risk_category": "predicted_risk_category",
                              "tmax_f": "forecast_tmax_c", "precip_f": "forecast_precip_mm"})
    if names is not None:
        out = out.merge(names, on="ward_id", how="left")
    out["forecast_origin_date"] = origin.date()
    out["model_name"] = bundle["name"]
    out["data_origin"] = data_origin
    cols = ["ward_id", "ward_name", "forecast_date", "horizon_day", "predicted_lst_c", "predicted_hsi",
            "predicted_risk_category", "forecast_tmax_c", "forecast_precip_mm", "forecast_origin_date",
            "model_name", "data_origin"]
    cols = [c for c in cols if c in out.columns]
    res = out[cols].sort_values(["ward_id", "forecast_date"]).reset_index(drop=True)
    res["forecast_date"] = res["forecast_date"].dt.date
    if out_csv is not False:
        p = Path(out_csv or config.FORECAST_CSV)
        p.parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(p, index=False)
    return res
