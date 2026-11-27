"""Unit tests on SYNTHETIC fixtures (code correctness only - not project results)."""
import numpy as np
import pandas as pd
import pytest

from src import config, preprocessing as pp, heat_stress_index as hsi, validation as val
from src import feature_extraction as fe, forecasting as fc, data_collection as dc
from tests import fixtures as fx


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    wards = fx.make_fixture_project(root, with_daily=False)
    return root, wards


# ---------------------------------------------------------- preprocessing --
def test_clean_array_flags_not_fills():
    a = np.array([1.0, -999.0, np.nan, 500.0, 20.0])
    out, rep = pp.clean_array(a, nodata=-999, valid_range=(0, 100))
    assert np.isnan(out[1]) and np.isnan(out[2]) and np.isnan(out[3])
    assert rep == {"nodata_values": 1, "non_finite": 1, "out_of_range": 1}


def test_normalize_constant_returns_nan_not_fake_spread():
    assert np.isnan(pp.normalize([5, 5, 5])).all()
    assert pp.normalize([0, 5, 10]).tolist() == [0, 0.5, 1]


def test_outliers_flagged():
    x = np.r_[np.ones(30) * 10 + np.random.RandomState(0).randn(30) * .1, 99]
    assert pp.detect_outliers(x, "iqr")[-1] and pp.detect_outliers(x, "mad", 3.5)[-1]


def test_kelvin_detected():
    a, msg = pp.harmonise_lst_units(np.array([310.0, 305.0]))
    assert a[0] < 50 and "Kelvin" in msg


# ----------------------------------------------------------------- wards ---
def test_ward_validation_pass_and_fail(project):
    _, wards = project
    checks = val.validate_wards(wards)
    assert val.summarize(checks)["FAIL"] == 0
    bad = pd.concat([wards, wards.iloc[[0]]], ignore_index=True)
    st = {c.name: c.status for c in val.validate_wards(bad)}
    assert st["ward_count"] == "FAIL" and st["ward_id_unique"] == "FAIL"


def test_standardize_wards_extracts_numbers(project, tmp_path):
    _, wards = project
    raw = wards.rename(columns={"ward_name": "name"}).drop(columns="ward_id")
    p = tmp_path / "raw.geojson"
    raw.to_file(p, driver="GeoJSON")
    out = dc.standardize_wards(p)
    assert len(out) == 65 and out["ward_id"].tolist() == list(range(1, 66))


def test_overpass_relation_to_polygon():
    sq = [{"lat": 10, "lon": 78}, {"lat": 10, "lon": 79}, {"lat": 11, "lon": 79}, {"lat": 11, "lon": 78}, {"lat": 10, "lon": 78}]
    data = {"elements": [{"type": "relation", "id": 1, "tags": {"name": "Ward 7"},
                          "members": [{"type": "way", "role": "outer", "geometry": sq[:3]},
                                      {"type": "way", "role": "outer", "geometry": sq[2:]}]}]}
    g = dc.overpass_json_to_wards(data)
    assert len(g) == 1 and g.geometry[0].area == pytest.approx(1.0) and g.ward_id[0] == 7


# ------------------------------------------------------- zonal statistics --
def test_zonal_fallback_for_coarse_raster(project):
    root, wards = project
    rp = config.resolve_rasters(root / "data" / "raw" / "rasters")
    z = fe.zonal_table(wards, rp["rain"], "rain")
    assert z["rain_method"].isin(["centre", "touched", "nearest"]).any()
    assert z["rain_mean"].notna().sum() >= 60   # coarse pixels no longer leave wards empty
    assert set(z["rain_method"]) - {"centre"}   # fallback chain was actually exercised


def test_full_feature_table_units_and_shape(project):
    root, wards = project
    rp = config.resolve_rasters(root / "data" / "raw" / "rasters")
    t = fe.build_ward_features(wards, rp)
    assert len(t) == 65 and not t["ward_id"].duplicated().any()
    assert t["lst_mean"].between(20, 50).all()
    assert t["pop_density_per_km2"].notna().all() and (t["pop_density_per_km2"] > 0).all()
    assert val.summarize(val.validate_feature_table(t))["FAIL"] == 0


# ------------------------------------------------------------------- HSI ---
def _toy():
    r = np.random.RandomState(0)
    return pd.DataFrame({"ward_id": range(1, 66), "lst_mean": 35 + 3 * r.rand(65), "ndvi_mean": 0.2 + 0.5 * r.rand(65),
                         "pop_density_per_km2": 1000 + 20000 * r.rand(65), "rain_mean": 350 + r.rand(65)})


def test_ahp_weights_consistent_and_sum_to_one():
    w, cr = hsi.ahp_weights()
    assert cr < 0.10 and sum(w.values()) == pytest.approx(1) and w["lst"] == max(w.values())


def test_hsi_range_direction_and_all_classes_used():
    df = _toy()
    out, ref, dist = hsi.run_spatial_hsi(df)
    assert out["hsi"].between(0, 1).all() and dist["all_classes_used"]
    assert "rain" in ref.dropped                      # near-constant rainfall not stretched into fake contrast
    hot = df.assign(lst_mean=df["lst_mean"] + 0)       # direction: higher LST -> higher HSI, higher NDVI -> lower
    i = df["lst_mean"].idxmax(); j = df["ndvi_mean"].idxmax()
    base = out["hsi"]
    d2 = hsi.apply_reference(df.assign(lst_mean=df["lst_mean"].where(df.index != 0, df["lst_mean"].max())), ref)
    assert d2.loc[0, "hsi"] >= base[0]
    d3 = hsi.apply_reference(df.assign(ndvi_mean=df["ndvi_mean"].where(df.index != 0, df["ndvi_mean"].max())), ref)
    assert d3.loc[0, "hsi"] <= base[0]


def test_hsi_hand_calculation():
    df = pd.DataFrame({"lst_mean": [30., 40.], "ndvi_mean": [0.2, 0.8],
                       "pop_density_per_km2": [0., 10.], "rain_mean": [1., 2.]})
    ref = hsi.fit_reference(df, weight_method="equal", min_cv={})
    ref.weights = {"lst": 0.4, "pop_density": 0.2, "ndvi": 0.1, "rain": 0.3}
    out = hsi.apply_reference(df, ref)
    # ward 0: lst_n=0, pop_n=0, (1-ndvi_n)=1, (1-rain_n)=1 -> 0.1 + 0.3 = 0.4
    # ward 1: lst_n=1, pop_n=1, (1-ndvi_n)=0, (1-rain_n)=0 -> 0.4 + 0.2 = 0.6
    assert out["hsi"].tolist() == pytest.approx([0.4, 0.6])


def test_sensitivity_returns_correlations():
    s = hsi.sensitivity_analysis(_toy())
    assert len(s) == 3 and (s["spearman_rho"] > 0.3).all()


def test_classify_unused_class_detected():
    cats = hsi.classify([0.1, 0.2, 0.3], [0.5, 0.7, 0.9])
    assert set(cats.dropna()) == {"Low"}   # the failure mode of the original notebook is detectable
    df = pd.DataFrame({"hsi": [0.1, 0.2, 0.3], "risk_category": cats})
    assert not hsi.distribution_report(df)["all_classes_used"]


# ------------------------------------------------------------ forecasting --
def test_chronological_split_has_gap_and_order():
    d = pd.date_range("2020-01-01", periods=1000)
    tr, va, te = fc.chronological_split(d)
    assert tr.max() < va.min() < va.max() < te.min()
    assert (va.min() - tr.max()).days > fc.config.FORECAST_HORIZON
    assert (te.min() - va.max()).days > fc.config.FORECAST_HORIZON


def test_forecast_end_to_end_on_fixture(tmp_path):
    root = tmp_path
    wards = fx.make_fixture_project(root)
    feats = pd.DataFrame({"ward_id": wards.ward_id, "ward_name": wards.ward_name, "ndvi_mean": 0.4, "pop_density_per_km2": 5000.0})
    feats["ndvi_mean"] += np.linspace(-.1, .1, 65)
    lst = fc.load_gee_daily_lst(root / "data" / "raw" / "gee")
    wx = fc.load_weather(root / "data" / "raw" / "weather" / "weather_archive.csv", root / "data" / "raw" / "weather" / "weather_forecast.csv")
    panel = fc.build_panel(lst, wx, feats)
    assert panel["lst_c"].isna().any()            # cloud gaps preserved, not filled
    res = fc.train_and_compare(panel, max_train_rows=60000, models_dir=tmp_path / "m", results_dir=tmp_path / "r")
    comp = res["comparison"]
    assert {"baseline_persistence", "baseline_climatology"} <= set(comp["model"])
    sp = res["split"]
    assert sp["train"][1] < sp["val"][0] < sp["val"][1] < sp["test"][0]          # no leakage across time
    ref = fc.fit_daily_reference(panel)
    out = fc.forecast_next_days(res["bundle"], panel, ref, data_origin="test_fixture", out_csv=tmp_path / "f.csv")
    assert len(out) == 65 * 7 and out["ward_id"].nunique() == 65 and out["forecast_date"].nunique() == 7
    assert out["predicted_hsi"].between(0, 1).all() and out["predicted_lst_c"].notna().all()
    assert (out["data_origin"] == "test_fixture").all()
    # deterministic: a second forecast gives identical numbers (the original notebook used np.random)
    out2 = fc.forecast_next_days(res["bundle"], panel, ref, data_origin="test_fixture", out_csv=False)
    pd.testing.assert_frame_equal(out, out2)
