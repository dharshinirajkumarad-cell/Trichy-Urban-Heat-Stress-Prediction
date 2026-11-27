"""Model comparison utilities.

Three different tasks are kept separate on purpose:

1. HSI ESTIMATION  - deterministic formula in heat_stress_index.py. Training a model to
   re-predict an index from its own inputs only re-learns the formula, so no ML score is
   reported for it.
2. RISK CLASSIFICATION - rule-based thresholds on HSI (heat_stress_index.classify).
3. FORECASTING     - forecasting.py (chronological split, baselines, 7-day horizon).

This module provides:
  * metrics()                  MAE / RMSE / R2
  * spatial_driver_analysis()  explains WHICH factors relate to ward surface temperature, using
                               spatial block cross-validation (neighbouring wards never sit in
                               both train and test). Only 65 wards -> treat as exploratory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from . import config


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[ok], y_pred[ok]
    return {"MAE": float(mean_absolute_error(yt, yp)),
            "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "R2": float(r2_score(yt, yp)) if len(yt) > 1 else float("nan"), "n": int(ok.sum())}


def candidate_models(random_state: int = config.RANDOM_STATE) -> dict:
    models = {
        "LinearRegression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
        "DecisionTree": make_pipeline(SimpleImputer(strategy="median"), DecisionTreeRegressor(max_depth=4, min_samples_leaf=3, random_state=random_state)),
        "RandomForest": make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=random_state, n_jobs=-1)),
        "GradientBoosting": make_pipeline(SimpleImputer(strategy="median"), GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=random_state)),
    }
    try:  # optional
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=random_state, n_jobs=-1)
    except Exception:
        pass
    return models


def spatial_blocks(xy: np.ndarray, n_blocks: int = 5, random_state: int = config.RANDOM_STATE) -> np.ndarray:
    """Cluster ward centroids into spatial blocks used as CV groups."""
    return KMeans(n_clusters=n_blocks, n_init=10, random_state=random_state).fit_predict(xy)


def spatial_driver_analysis(features: pd.DataFrame, target: str = "lst_mean",
                            predictors=("ndvi_mean", "pop_density_per_km2", "rain_mean"),
                            n_blocks: int = 5) -> dict:
    """Out-of-fold performance of several regressors + permutation importance.

    Returns dict(comparison=DataFrame, oof=DataFrame, importance=DataFrame, best=str, predictors=list)
    """
    need = {"cx", "cy"}
    if not need <= set(features.columns):
        raise ValueError("features needs ward centroid columns cx, cy (the pipeline adds them)")
    preds = [p for p in predictors if p in features and features[p].notna().all() and features[p].nunique() > 1]
    df = features.dropna(subset=[target]).reset_index(drop=True)
    preds = [p for p in preds if p in df]
    if not preds:
        raise ValueError("no usable predictors")
    X, y = df[preds].values, df[target].values
    groups = spatial_blocks(df[["cx", "cy"]].values, min(n_blocks, len(df) // 3))
    gkf = GroupKFold(n_splits=min(n_blocks, len(np.unique(groups))))
    rows, oof_all, imp_all = [], {}, {}
    rng = np.random.RandomState(config.RANDOM_STATE)
    for name, model in candidate_models().items():
        oof = np.full(len(df), np.nan)
        imps = np.zeros(len(preds))
        for tr, te in gkf.split(X, y, groups):
            model.fit(X[tr], y[tr])
            oof[te] = model.predict(X[te])
            base = metrics(y[te], oof[te])["MAE"]
            for j in range(len(preds)):  # permutation importance on the held-out block
                d = []
                for _ in range(10):
                    Xp = X[te].copy()
                    Xp[:, j] = rng.permutation(Xp[:, j])
                    d.append(metrics(y[te], model.predict(Xp))["MAE"] - base)
                imps[j] += np.mean(d) / gkf.n_splits
        rows.append({"model": name, **metrics(y, oof)})
        oof_all[name] = oof
        imp_all[name] = imps
    comp = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    best = comp.loc[0, "model"]
    # baseline: always predict the training mean (R2 ~ 0 means the factors explain nothing spatially)
    base_oof = np.full(len(df), np.nan)
    for tr, te in gkf.split(X, y, groups):
        base_oof[te] = y[tr].mean()
    comp.loc[len(comp)] = {"model": "Baseline_mean", **metrics(y, base_oof)}
    oof_df = pd.DataFrame({"ward_id": df["ward_id"], "actual": y, "predicted": oof_all[best]})
    oof_df["residual"] = oof_df["actual"] - oof_df["predicted"]
    importance = pd.DataFrame({"feature": preds, "importance_MAE_increase": imp_all[best]}).sort_values(
        "importance_MAE_increase", ascending=False)
    return {"comparison": comp, "oof": oof_df, "importance": importance, "best": best,
            "predictors": preds, "target": target}
