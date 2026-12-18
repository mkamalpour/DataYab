"""Regression coverage for voting and stacking ensembles."""

import numpy as np
import pandas as pd
import pytest

from backend.core import DataYabCore


@pytest.fixture
def core():
    c = DataYabCore()
    x = np.arange(120, dtype=float)
    c.data_loader._set_dataset(
        pd.DataFrame(
            {"amount": x, "group": ["a", "b", "c"] * 40, "target": ["no", "yes"] * 60}
        )
    )
    return c


def test_classification_ensembles(core):
    core.split_data("target")
    core.train("Logistic Regression", max_iter=200)
    core.train("Decision Tree", max_depth=3)
    core.train("Random Forest", n_estimators=20, max_depth=3)
    bases = ["Logistic Regression", "Decision Tree", "Random Forest"]

    for method in ["hard", "soft", "stack"]:
        result = core.train_ensemble(
            method, bases, meta_model="Logistic Regression"
        )
        assert result["success"]
        assert core.model_name == result["model"]
        prediction = core.predict({"amount": 60, "group": "a"})
        assert "prediction" in prediction

    names = core.get_trained_models()
    assert any(name.startswith("Hard Voting") for name in names)
    assert any(name.startswith("Soft Voting") for name in names)
    assert any(name.startswith("Stacked") for name in names)


def test_ensemble_validation_errors(core):
    core.split_data("target")
    core.train("Logistic Regression")

    with pytest.raises(ValueError, match="at least two"):
        core.train_ensemble("soft", ["Logistic Regression"])

    with pytest.raises(ValueError, match="distinct"):
        core.train_ensemble(
            "soft", ["Logistic Regression", "Logistic Regression"]
        )

    with pytest.raises(ValueError, match="first"):
        core.train_ensemble("soft", ["Logistic Regression", "Random Forest"])


def test_regression_soft_ensemble(core):
    core.df["target"] = core.df["amount"] * 2.5 + 3
    core.split_data("target", problem_type="regression")
    core.train("Linear Regression")
    core.train("Ridge")

    result = core.train_ensemble(
        "soft",
        ["Linear Regression", "Ridge"],
        meta_model="Ridge",
    )
    assert result["success"]
    assert core.predict({"amount": 12, "group": "a"})["prediction"] is not None