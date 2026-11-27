"""Publication-quality figures (PNG, 300 dpi). All functions take data in, write a PNG, return the path."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

DPI = 300
RISK_COLORS = {"Low": "#2c7bb6", "Moderate": "#ffffbf", "High": "#fdae61", "Severe": "#d7191c"}


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _decorate_map(ax, gdf):
    """North arrow + scale bar (in km, computed in the projected CRS)."""
    ax.set_axis_off()
    ax.annotate("N", xy=(0.95, 0.95), xytext=(0.95, 0.85), xycoords="axes fraction", ha="center",
                fontsize=11, fontweight="bold", arrowprops=dict(arrowstyle="-|>", color="black"))
    g = gdf.to_crs(config.PROJECTED_CRS)
    minx, miny, maxx, maxy = g.total_bounds
    km = max(1, int(round((maxx - minx) / 1000 / 5)))
    x0, y0 = minx + (maxx - minx) * 0.05, miny - (maxy - miny) * 0.03
    ax.plot([x0, x0 + km * 1000], [y0, y0], color="black", lw=3, solid_capstyle="butt", transform=ax.transData)
    ax.text(x0 + km * 500, y0 - (maxy - miny) * 0.03, f"{km} km", ha="center", va="top", fontsize=9)


def choropleth(gdf, column, title, path, cmap="YlOrRd", label=None, categorical=False, annotate_ids=True):
    g = gdf.to_crs(config.PROJECTED_CRS)
    fig, ax = plt.subplots(figsize=(8, 8))
    if categorical:
        order = [c for c in RISK_COLORS if c in set(g[column].astype(str))]
        for c in order:
            g[g[column].astype(str) == c].plot(ax=ax, color=RISK_COLORS[c], edgecolor="black", linewidth=0.4, label=c)
        ax.legend(title="Heat risk", loc="lower right", frameon=True)
    else:
        g.plot(column=column, ax=ax, cmap=cmap, edgecolor="black", linewidth=0.4, legend=True,
               legend_kwds={"label": label or column, "shrink": 0.7}, missing_kwds={"color": "lightgrey", "label": "no data"})
    if annotate_ids and len(g) <= 80:
        for _, r in g.iterrows():
            c = r.geometry.representative_point()
            ax.text(c.x, c.y, str(int(r["ward_id"])), fontsize=5, ha="center", va="center")
    ax.set_title(title, fontsize=13, fontweight="bold")
    _decorate_map(ax, gdf)
    return _save(fig, path)


def trend_plot(df: pd.DataFrame, x: str, ys: dict, title, path, ylabel):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for col, lab in ys.items():
        ax.plot(df[x], df[col], label=lab, lw=1.5)
    ax.set_title(title, fontweight="bold"); ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.legend()
    fig.autofmt_xdate()
    return _save(fig, path)


def model_comparison_plot(comp: pd.DataFrame, path, metric="MAE", title="Model comparison (lower is better)"):
    cols = [c for c in comp.columns if c.endswith(metric)]
    d = comp.set_index("model")[cols]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    d.plot.bar(ax=ax, rot=30)
    ax.set_ylabel(metric); ax.set_title(title, fontweight="bold"); ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def actual_vs_predicted(y, yhat, path, title="Actual vs predicted", unit="deg C"):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(yhat, y, s=6, alpha=0.35)
    lo, hi = np.nanmin([y.min(), yhat.min()]), np.nanmax([y.max(), yhat.max()])
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="perfect")
    ax.set_xlabel(f"Predicted ({unit})"); ax.set_ylabel(f"Actual ({unit})"); ax.set_title(title, fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, path)


def residual_plot(y, yhat, path, title="Residuals"):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    r = y - yhat
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].scatter(yhat, r, s=6, alpha=0.35); axs[0].axhline(0, color="r", ls="--")
    axs[0].set_xlabel("Predicted"); axs[0].set_ylabel("Residual (actual - predicted)"); axs[0].grid(alpha=0.3)
    axs[1].hist(r[np.isfinite(r)], bins=40, color="#4c72b0"); axs[1].set_xlabel("Residual"); axs[1].set_ylabel("Count")
    fig.suptitle(title, fontweight="bold")
    return _save(fig, path)


def importance_plot(imp: pd.DataFrame, path, title="Feature importance (permutation, increase in MAE)"):
    d = imp.sort_values("importance_MAE_increase").tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(d["feature"], d["importance_MAE_increase"], color="#55a868")
    ax.set_xlabel("MAE increase when feature is shuffled"); ax.set_title(title, fontweight="bold"); ax.grid(axis="x", alpha=0.3)
    return _save(fig, path)


def forecast_plot(fc: pd.DataFrame, path, title="Seven-day forecast by ward"):
    fig, ax = plt.subplots(figsize=(10, 5))
    d = pd.to_datetime(fc["forecast_date"])
    for _, grp in fc.assign(d=d).groupby("ward_id"):
        ax.plot(grp["d"], grp["predicted_hsi"], color="grey", alpha=0.25, lw=0.8)
    mean = fc.assign(d=d).groupby("d")["predicted_hsi"].agg(["mean", "min", "max"])
    ax.plot(mean.index, mean["mean"], color="black", lw=2.5, label="city mean")
    ax.fill_between(mean.index, mean["min"], mean["max"], alpha=0.12, color="orange", label="ward range")
    ax.set_ylabel("Predicted HSI (0-1)"); ax.set_title(title, fontweight="bold"); ax.legend(); ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    return _save(fig, path)
