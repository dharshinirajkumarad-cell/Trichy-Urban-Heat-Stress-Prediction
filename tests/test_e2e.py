"""End-to-end run of the CLI + dashboard on SYNTHETIC fixtures (tests the software, not the science)."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from tests import fixtures as fx

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fixture_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    fx.make_fixture_project(root)
    env = {**os.environ, "TRICHY_PROJECT_ROOT": str(root), "PYTHONPATH": str(REPO)}
    r = subprocess.run([sys.executable, "-m", "src.pipeline", "all", "--data-origin", "test_fixture"],
                       cwd=REPO, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return root


def test_outputs_exist_and_are_sane(fixture_root):
    P = fixture_root
    hsi = pd.read_csv(P / "data/processed/ward_hsi.csv")
    assert len(hsi) == 65 and hsi["risk_category"].nunique() == 4
    fc = pd.read_csv(P / "results/predictions/seven_day_forecast.csv")
    assert len(fc) == 455 and fc["forecast_date"].nunique() == 7 and set(fc["data_origin"]) == {"test_fixture"}
    for f in ["map_risk_category.png", "map_hsi.png", "01_ward_boundaries.png"]:
        assert (P / "results/maps" / f).stat().st_size > 10_000
    for f in ["forecast_seven_day.png", "forecast_residuals.png", "spatial_feature_importance.png"]:
        assert (P / "results/graphs" / f).exists()
    assert (P / "results/forecast_model_comparison.csv").exists()


def test_dashboard_pages_run(fixture_root, monkeypatch):
    import importlib
    from src import config
    monkeypatch.setenv("TRICHY_PROJECT_ROOT", str(fixture_root))
    importlib.reload(config)          # config reads the env var at import time
    from streamlit.testing.v1 import AppTest
    for page in ["Home", "Ward-level analysis", "Historical analysis", "Seven-day forecast", "Model performance"]:
        at = AppTest.from_file(str(REPO / "dashboard" / "app.py"), default_timeout=120)
        at.run()
        assert not at.exception, (page, at.exception)
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, [str(e.value) for e in at.exception])
        assert any("TEST FIXTURE" in e.value for e in at.error)   # synthetic data is always flagged
    monkeypatch.delenv("TRICHY_PROJECT_ROOT")
    importlib.reload(config)          # restore default paths for other tests
