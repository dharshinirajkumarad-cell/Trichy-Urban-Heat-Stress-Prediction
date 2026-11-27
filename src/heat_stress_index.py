"""Heat Stress Index (HSI) and heat-risk classification.

Definition (all factors normalised to 0-1, weights sum to 1):

    HSI = w_lst * LST_n  +  w_pop * POP_n  +  w_ndvi * (1 - NDVI_n)  +  w_rain * (1 - RAIN_n)

This is the same conceptual formula as the original brief (LST and population raise stress;
vegetation and rainfall lower it). Writing "1 - x" instead of "- x" keeps HSI in [0, 1] so it is
easy to interpret: 0 = least stressed, 1 = most stressed *relative to the reference data*.

IMPORTANT interpretation limits (also in docs/methodology.md):
  * HSI is a RELATIVE composite index, not a physical temperature or a health-outcome model.
  * LST is surface temperature from satellites, not air temperature.
  * Default weights are EXPERT-JUDGEMENT (AHP) values that you and your guide must review;
    they are not taken from a specific paper. Use `sensitivity_analysis` to show how much the
    ward ranking depends on that choice.
  * A factor that barely varies between wards (rainfall at 5 km) is dropped from the SPATIAL index
    rather than min-max stretched, because stretching tiny differences would create fake contrast.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import preprocessing as pp

FACTORS = ("lst", "pop_density", "ndvi", "rain")
DIRECTION = {"lst": +1, "pop_density": +1, "ndvi": -1, "rain": -1}
COLUMNS_SPATIAL = {"lst": "lst_mean", "pop_density": "pop_density_per_km2", "ndvi": "ndvi_mean", "rain": "rain_mean"}
COLUMNS_DAILY = {"lst": "lst_c", "pop_density": "pop_density_per_km2", "ndvi": "ndvi_mean", "rain": "rain_ant_7d"}
LABELS = ["Low", "Moderate", "High", "Severe"]

# Expert pairwise comparison (Saaty 1-9 scale); order = FACTORS.
# ASSUMPTION made by the project author's assistant, NOT from a paper: LST is the direct hazard
# (3x more important than vegetation or population exposure, 7x more than rainfall).
DEFAULT_AHP_MATRIX = np.array([
    #  lst   pop   ndvi  rain
    [1.0,   3.0,  3.0,  7.0],   # lst
    [1/3,   1.0,  1.0,  5.0],   # pop_density
    [1/3,   1.0,  1.0,  5.0],   # ndvi
    [1/7,   1/5,  1/5,  1.0],   # rain
])
_RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}


# --------------------------------------------------------------- weights --
def equal_weights(factors=FACTORS) -> dict:
    return {f: 1 / len(factors) for f in factors}


def ahp_weights(matrix: np.ndarray = DEFAULT_AHP_MATRIX, factors=FACTORS) -> tuple[dict, float]:
    """Principal-eigenvector AHP weights and consistency ratio (CR < 0.10 is acceptable)."""
    vals, vecs = np.linalg.eig(matrix)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    n = len(factors)
    ci = (vals[k].real - n) / (n - 1)
    cr = ci / _RI[n] if _RI.get(n) else 0.0
    return dict(zip(factors, w)), float(cr)


def entropy_weights(oriented: pd.DataFrame) -> dict:
    """Shannon-entropy weights from oriented 0-1 factor columns (more variation -> more weight)."""
    x = oriented.clip(lower=1e-12)
    p = x / x.sum()
    n = len(x)
    e = -(p * np.log(p)).sum() / np.log(n)
    d = 1 - e
    w = d / d.sum()
    return w.to_dict()


def _renorm(w: dict, keep) -> dict:
    s = sum(w[k] for k in keep)
    return {k: w[k] / s for k in keep}


# ------------------------------------------------------------- reference --
@dataclass
class HSIReference:
    """Everything needed to compute HSI/risk on NEW data in exactly the same way."""
    weights: dict
    bounds: dict                   # factor -> [lo, hi] used for normalisation
    thresholds: list               # 3 cut points between the 4 classes
    labels: list = field(default_factory=lambda: list(LABELS))
    columns: dict = field(default_factory=lambda: dict(COLUMNS_SPATIAL))
    dropped: dict = field(default_factory=dict)   # factor -> reason
    weight_method: str = "ahp"
    threshold_method: str = "quantile"
    notes: str = ""

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def load(path) -> "HSIReference":
        return HSIReference(**json.loads(Path(path).read_text()))


def oriented_factor(values, factor: str, bounds) -> np.ndarray:
    z = pp.normalize(values, tuple(bounds))
    return z if DIRECTION[factor] > 0 else 1 - z


def fit_reference(df: pd.DataFrame, columns: dict | None = None, weight_method: str = "ahp",
                  threshold_method: str = "quantile", min_cv: dict | None = None,
                  bounds: dict | None = None, quantiles=(0.25, 0.50, 0.75)) -> HSIReference:
    """Learn normalisation bounds, weights and class thresholds from `df`.

    min_cv: factors whose coefficient of variation (std/mean) is below the value are dropped.
            Default {"rain": 0.05}: <5 % variation between wards = not a spatial driver.
    bounds: optional fixed bounds {factor: (lo, hi)}; default = min/max of df.
    """
    columns = dict(columns or COLUMNS_SPATIAL)
    min_cv = {"rain": 0.05} if min_cv is None else min_cv
    use, dropped = [], {}
    for f in FACTORS:
        col = columns.get(f)
        if col is None or col not in df or df[col].notna().sum() == 0:
            dropped[f] = "column missing or entirely NaN"
            continue
        s = df[col].astype(float)
        if f in min_cv and s.mean() != 0 and (s.std() / abs(s.mean())) < min_cv[f]:
            dropped[f] = f"coefficient of variation {s.std() / abs(s.mean()):.3f} < {min_cv[f]} (not a spatial driver)"
            continue
        if s.nunique() < 2:
            dropped[f] = "constant"
            continue
        use.append(f)
    if len(use) < 2:
        raise ValueError(f"Need at least 2 usable factors, got {use}; dropped: {dropped}")
    b = {f: (tuple(bounds[f]) if bounds and f in bounds else pp.minmax_bounds(df[columns[f]])) for f in use}
    oriented = pd.DataFrame({f: oriented_factor(df[columns[f]].values, f, b[f]) for f in use}).dropna()
    if weight_method == "equal":
        w = equal_weights(use)
    elif weight_method == "ahp":
        w_all, cr = ahp_weights()
        if cr >= 0.10:
            raise ValueError(f"AHP matrix inconsistent (CR={cr:.2f})")
        w = _renorm(w_all, use)
    elif weight_method == "entropy":
        w = entropy_weights(oriented)
    else:
        raise ValueError("weight_method must be equal | ahp | entropy")
    hsi = sum(w[f] * oriented[f] for f in use)
    thr = list(np.quantile(hsi, quantiles)) if threshold_method == "quantile" else natural_breaks(hsi.values)
    return HSIReference(weights=w, bounds={f: list(v) for f, v in b.items()}, thresholds=[float(t) for t in thr],
                        columns=columns, dropped=dropped, weight_method=weight_method,
                        threshold_method=threshold_method)


def apply_reference(df: pd.DataFrame, ref: HSIReference) -> pd.DataFrame:
    """Add contrib_<factor>, hsi and risk_category columns (original df is not modified)."""
    out = df.copy()
    hsi = pd.Series(0.0, index=out.index)
    for f, w in ref.weights.items():
        z = oriented_factor(out[ref.columns[f]].values, f, ref.bounds[f])
        out[f"contrib_{f}"] = w * z
        hsi = hsi + out[f"contrib_{f}"]
    out["hsi"] = hsi
    out["risk_category"] = classify(out["hsi"], ref.thresholds, ref.labels)
    return out


# ------------------------------------------------------- classification ---
def natural_breaks(values, k: int = 4) -> list:
    """1-D k-means (Jenks-like) class breaks: midpoints between sorted cluster centres."""
    from sklearn.cluster import KMeans
    x = np.asarray(values, dtype=float).reshape(-1, 1)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
    c = np.sort(km.cluster_centers_.ravel())
    return list((c[:-1] + c[1:]) / 2)


def classify(hsi, thresholds, labels=LABELS) -> pd.Categorical:
    """Map HSI to ordered categories using `thresholds` (len = n_classes-1); NaN stays NaN."""
    h = np.asarray(hsi, dtype=float)
    idx = np.digitize(h, thresholds, right=False)
    cats = pd.Categorical([labels[i] if np.isfinite(v) else None for i, v in zip(idx, h)],
                          categories=labels, ordered=True)
    return cats


def distribution_report(df: pd.DataFrame) -> dict:
    """Checks that the classification is meaningful (every class used, no collapse)."""
    counts = df["risk_category"].value_counts().reindex(LABELS).fillna(0).astype(int).to_dict()
    return {"counts": counts, "all_classes_used": all(v > 0 for v in counts.values()),
            "hsi_min": float(df["hsi"].min()), "hsi_max": float(df["hsi"].max()),
            "hsi_mean": float(df["hsi"].mean()), "hsi_std": float(df["hsi"].std()),
            "hsi_skew": float(df["hsi"].skew())}


# ----------------------------------------------------------- sensitivity --
def sensitivity_analysis(df: pd.DataFrame, columns: dict | None = None, top_n: int = 10) -> pd.DataFrame:
    """How much does the ward ranking change with the weighting method?"""
    refs = {m: fit_reference(df, columns, weight_method=m) for m in ("equal", "ahp", "entropy")}
    res = {m: apply_reference(df, r)["hsi"] for m, r in refs.items()}
    rows = []
    for a in res:
        for b in res:
            if a < b:
                rho = spearmanr(res[a], res[b]).statistic
                ta = set(res[a].nlargest(top_n).index)
                tb = set(res[b].nlargest(top_n).index)
                rows.append({"method_a": a, "method_b": b, "spearman_rho": float(rho),
                             f"top{top_n}_overlap": len(ta & tb)})
    return pd.DataFrame(rows)


def run_spatial_hsi(features: pd.DataFrame, weight_method="ahp", threshold_method="quantile"):
    """Convenience: fit on ward table, apply, return (table, reference, distribution report)."""
    ref = fit_reference(features, COLUMNS_SPATIAL, weight_method, threshold_method)
    out = apply_reference(features, ref)
    out["hsi_rank"] = out["hsi"].rank(ascending=False, method="min").astype(int)
    return out, ref, distribution_report(out)
