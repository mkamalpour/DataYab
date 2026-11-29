from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from backend.modules.experiment import combine_csv_files, predict_experiment, run_experiment
from backend.modules.heart_failure_features import HeartFailureFeatures, _REQUIRED


def csv_file(name, text):
    file = BytesIO(text.encode())
    file.name = name
    return file


def test_csv_schema_must_match():
    with pytest.raises(ValueError, match="same columns"):
        combine_csv_files([csv_file("a.csv", "x,y\n1,2"), csv_file("b.csv", "x,z\n1,2")])


def test_final_file_is_reserved_and_validation_moves_forward():
    files = [
        csv_file(f"part{i}.csv", "x,y\n" + "\n".join(f"{x},{2*x}" for x in range(i*4, i*4+4)))
        for i in range(5)
    ]
    frame, groups = combine_csv_files(files)
    result = run_experiment(frame, groups, target="y", task="regression",
                            model="Linear", holdout="final_file", folds=3)
    assert result["folds"]["Training rows"].tolist() == [4, 8, 12]
    assert result["predictions"]["Source"].unique().tolist() == ["part4.csv"]
    assert result["predictions"]["Combined row"].tolist() == [17, 18, 19, 20]
    assert result["predictions"]["Source row"].tolist() == [1, 2, 3, 4]
    assert result["summary"]["RMSE"] == pytest.approx(0, abs=1e-10)


def test_feature_selection_is_reported_for_each_outer_fold():
    x = np.arange(90)
    frame = pd.DataFrame({"x": x, "category": np.where(x % 2, "a", "b"), "y": x % 3})
    result = run_experiment(frame, ["single.csv"] * len(frame), target="y", task="classification",
                            model="Linear", holdout="random", folds=3, tune_features=True)
    assert len(result["folds"]["Selected features"]) == 3
    assert not result["feature_search"].empty
    assert len(result["predictions"]) == 18
    assert not result["feature_ranks"].empty


def test_heart_failure_aggregates_are_learned_from_fit_rows():
    frame = pd.DataFrame({column: [1., 2., 3., 4.] for column in _REQUIRED})
    recipe = HeartFailureFeatures().fit(frame)
    held_out = frame.iloc[:1].assign(nt_probnp=100, systolic_bp=100)
    derived = recipe.transform(held_out)
    assert derived["very_high_ntprobnp"].iloc[0] == 1
    assert derived["bp_skew"].iloc[0] > 70
    assert frame.shape[1] == len(_REQUIRED)


def test_model_comparison_and_temporal_tuning_ignore_holdout_targets():
    frame = pd.DataFrame({"x": np.arange(100, dtype=float), "y": 3 * np.arange(100, dtype=float)})
    sources = np.repeat(["2011", "2012", "2013", "2014", "2015"], 20)
    settings = dict(target="y", task="regression", model=["Linear", "Decision Tree"],
                    holdout="final_file", folds=3, search="random", explain=True)
    result = run_experiment(frame, sources, **settings)
    changed = frame.copy()
    changed.loc[sources == "2015", "y"] += 500
    shifted = run_experiment(changed, sources, **settings)
    pd.testing.assert_frame_equal(result["leaderboard"], shifted["leaderboard"])
    assert result["winner"] == "Linear"
    assert result["summary"]["RMSE"] < shifted["summary"]["RMSE"]
    assert not result["dependence"].empty
    scored = predict_experiment(result["artifact"], frame.loc[sources == "2015"])
    np.testing.assert_allclose(scored["Predicted"], result["predictions"]["Predicted"])


def test_binary_threshold_predictions_preserve_original_class_labels():
    x = np.arange(100)
    frame = pd.DataFrame({"x": x, "y": np.where(x < 50, "low", "raised")})
    result = run_experiment(frame, ["table"] * len(frame), target="y", task="classification",
                            model="Linear", holdout="random", folds=3, tune_threshold=True)
    predictions = result["predictions"]
    assert result["positive_class"] == "raised"
    assert "ROC AUC" in result["summary"]
    np.testing.assert_array_equal(predictions["Predicted"],
                                  np.where(predictions["Probability (raised)"] >= result["threshold"], "raised", "low"))



def test_threshold_selection_ignores_holdout_labels():
    from backend.core import DataYabCore

    core = DataYabCore()
    values = np.arange(100)
    core._set_dataset(pd.DataFrame({"signal": values, "target": (values >= 50).astype(int)}))
    assert core.split_data("target", problem_type="classification")["success"]
    assert core.train("Logistic Regression")["success"]
    first = core.optimize_threshold()
    core.feature_engineer.y_test = 1 - core.feature_engineer.y_test
    second = core.optimize_threshold()
    assert first["all_results"] == second["all_results"]
    assert first["best_threshold"] == second["best_threshold"]
    assert first["predictions_at_best"]["accuracy"] != second["predictions_at_best"]["accuracy"]
