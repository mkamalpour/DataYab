"""Repeatable rendering checks for the local Streamlit workbench."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from backend.core import DataYabCore

APP = Path(__file__).resolve().parents[1] / "frontend" / "streamlit" / "app.py"


@pytest.mark.parametrize("state", ["empty", "numeric", "categorical", "trained"])
def test_workbench_states_render(state):
    app = AppTest.from_file(str(APP))
    if state != "empty":
        core = DataYabCore()
        frame = pd.DataFrame({"x": np.arange(40), "target": [0, 1] * 20})
        if state == "categorical":
            frame = pd.DataFrame({"group": ["a", "b"] * 20, "label": ["x", "y"] * 20})
        core._set_dataset(frame)
        if state == "trained":
            core.split_data("target")
            core.train("Decision Tree")
        app.session_state["core"] = core
        app.session_state["data_loaded"] = True
        app.session_state["split_done"] = state == "trained"
        app.session_state["model_trained"] = state == "trained"
    app.run(timeout=20)
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Data", "Experiments", "Modeling", "Predict", "Advanced analytics"]


def test_advanced_buttons_compute_and_persist_results():
    pytest.importorskip("statsmodels")
    core = DataYabCore()
    core._set_dataset(pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=60),
        "x": np.sin(np.arange(60) * 2 * np.pi / 7) + np.arange(60) / 10,
        "y": np.cos(np.arange(60)),
    }))
    app = AppTest.from_file(str(APP))
    app.session_state["core"] = core
    app.session_state["data_loaded"] = True
    app.run(timeout=20)
    for label, key in [("Run clustering", "cluster_result"),
                       ("Detect anomalies", "anomaly_result"),
                       ("Run time series analysis", "ts_result")]:
        next(button for button in app.button if button.label == label).click().run(timeout=30)
        assert not app.exception
        assert not app.error
        assert key in app.session_state


def test_clustering_comparison_uses_selected_scaling_and_reports_noise():
    core = DataYabCore()
    core._set_dataset(pd.DataFrame({
        "x": np.r_[np.linspace(0, 1, 15), np.linspace(20, 21, 15), 100],
        "y": np.r_[np.linspace(0, 1, 15), np.linspace(20, 21, 15), 100],
    }))
    app = AppTest.from_file(str(APP))
    app.session_state["core"] = core
    app.session_state["data_loaded"] = True
    app.run(timeout=20)
    next(box for box in app.selectbox if box.label == "Clustering scaling").select("Min–Max").run(timeout=20)
    next(field for field in app.number_input if field.label == "DBSCAN epsilon").set_value(0.05)
    next(button for button in app.button if button.label == "Compare clustering methods").click().run(timeout=30)
    assert not app.exception
    assert not app.error
    result, features = app.session_state["cluster_comparison"]
    assert features == ("x", "y")
    assert result["scaling"] == "minmax"
    assert set(result["comparison"]) == {"kmeans", "hierarchical", "gmm", "dbscan"}
    density = result["comparison"]["dbscan"]
    assert density["n_clusters"] == 2
    assert density["n_noise"] == 1
    assert density["silhouette"] > 0.9


def test_experiment_uses_working_table_and_renders_a_report():
    core = DataYabCore()
    core._set_dataset(pd.DataFrame({"x": np.arange(50), "outcome": np.arange(50) * 1.5}))
    app = AppTest.from_file(str(APP))
    app.session_state["core"] = core
    app.run(timeout=20)
    app.checkbox(key="experiment_working_table").check().run(timeout=20)
    app.selectbox(key="experiment_task").select("regression").run(timeout=20)
    app.button(key="experiment_run").click().run(timeout=30)
    assert not app.exception
    assert not app.error, [error.value for error in app.error]
    assert app.session_state["experiment_output"][1]["summary"]["RMSE"] < 1e-8
