"""Reproducible table experiments with a reserved holdout."""
import csv
from itertools import chain
from math import isfinite

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error,
    r2_score, root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.modules.heart_failure_features import HeartFailureFeatures
from backend.modules.modeling import model_catalog


def combine_csv_files(files):
    """Read same-schema tables in caller-specified order, retaining source per row."""
    frames, sources = [], []
    for file in files:
        name = file.name
        if name in sources:
            raise ValueError(f"CSV names must be unique: {name}")
        file.seek(0)
        header = next(csv.reader([file.readline().decode("utf-8-sig")]), [])
        if not header or len(header) != len(set(header)) or any(not col.strip() for col in header):
            raise ValueError(f"{name} needs unique, nonempty column names.")
        file.seek(0)
        frame = pd.read_csv(file)
        if frame.empty:
            raise ValueError(f"{name} contains no rows.")
        if frames and set(frame.columns) != set(frames[0].columns):
            raise ValueError(f"{name} does not have the same columns as {sources[0]}.")
        frames.append(frame)
        sources.append(name)
        if len(header) > 2_000 or sum(map(len, frames)) > 1_000_000:
            raise ValueError("Limit experiments to 1,000,000 rows and 2,000 columns.")
    if not frames:
        raise ValueError("Upload at least one CSV.")
    groups = pd.Series(chain.from_iterable([name] * len(frame) for name, frame in zip(sources, frames)))
    return pd.concat(frames, ignore_index=True), groups


def _model_names(task, catalog):
    common = {
        "Linear": "Logistic Regression" if task == "classification" else "Linear Regression",
        "Random forest": "Random Forest",
        "Extra trees": "Extra Trees",
    }
    return {**common, **{name: name for name in catalog if name not in common.values()}}


def experiment_models(task):
    """Available model labels for the selected task and installed dependencies."""
    return list(_model_names(task, model_catalog(task)))


def _metrics(task, actual, predicted):
    if task == "classification":
        return {
            "Accuracy": accuracy_score(actual, predicted),
            "Balanced accuracy": balanced_accuracy_score(actual, predicted),
            "Macro F1": f1_score(actual, predicted, average="macro", zero_division=0),
        }
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "R²": r2_score(actual, predicted) if len(actual) >= 2 and actual.nunique() > 1 else np.nan,
    }


def run_experiment(frame, groups, *, target, task, model, holdout, folds, recipe=None, tune_features=False):
    """Fit preprocessing separately in each fold and score the untouched holdout."""
    if task not in {"classification", "regression"} or holdout not in {"random", "final_file"}:
        raise ValueError("Choose a supported task and holdout.")
    if folds < 2 or len(frame) != len(groups):
        raise ValueError("Use at least two folds and supply a source for every row.")
    if tune_features and holdout != "random":
        raise ValueError("Feature-count tuning currently uses a random holdout.")
    if recipe not in {None, "heart_failure"}:
        raise ValueError("Choose a supported feature recipe.")
    groups = pd.Series(groups).reset_index(drop=True)
    response = frame[target].reset_index(drop=True)
    if task == "regression":
        numeric_response = pd.to_numeric(response, errors="coerce")
        if (response.notna() & ~numeric_response.map(isfinite)).any():
            raise ValueError("Regression requires a finite numeric target.")
        response = numeric_response
    valid = response.notna()
    y = response[valid]
    x = frame.drop(columns=target).reset_index(drop=True).loc[valid].copy()
    if x.empty or (task == "classification" and y.nunique() < 2):
        raise ValueError("Choose a target with enough observations and at least one predictor.")
    numeric = x.select_dtypes(include="number").columns.tolist()
    categorical = x.columns.difference(numeric, sort=False).tolist()
    x[numeric] = x[numeric].replace([np.inf, -np.inf], np.nan)
    for col in categorical:
        x[col] = x[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
    preprocessing = ColumnTransformer([
        ("number", make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler()), make_column_selector(dtype_include="number")),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                                   OneHotEncoder(handle_unknown="ignore")), make_column_selector(dtype_exclude="number")),
    ])
    catalog = model_catalog(task)
    names = _model_names(task, catalog)
    if model not in names:
        raise ValueError("Choose an available model.")
    if names[model] == "Hist Gradient Boosting":
        preprocessing.set_params(sparse_threshold=0)
    recipe_steps = [HeartFailureFeatures()] if recipe == "heart_failure" else []
    score = f_classif if task == "classification" else f_regression
    selection = [SelectKBest(score_func=score)] if tune_features else []
    pipeline = make_pipeline(*recipe_steps, preprocessing, *selection, catalog[names[model]])
    if holdout == "final_file":
        train = y.index[groups.loc[y.index] != groups.iloc[-1]]
        test = y.index[groups.loc[y.index] == groups.iloc[-1]]
    else:
        train, test = train_test_split(y.index.to_numpy(), test_size=0.2, random_state=42,
                                      stratify=y if task == "classification" else None)
    if len(test) < 2 or not len(train):
        raise ValueError("The split needs training rows and at least two labeled holdout rows.")
    train_y = y.loc[train]
    if task == "classification" and (train_y.nunique() != y.nunique() or train_y.value_counts().min() < folds):
        raise ValueError("Every class needs at least as many training examples as folds.")
    if holdout == "final_file":
        periods = groups.loc[train].unique()
        if len(periods) <= folds:
            raise ValueError("Forward validation needs one initial training file, one file per fold and a final holdout file.")
        validation = set(periods[-folds:])
        splits = (
            (train[groups.loc[train].isin(periods[:i])], train[groups.loc[train] == period])
            for i, period in enumerate(periods) if period in validation
        )
    else:
        cv = (StratifiedKFold if task == "classification" else KFold)(folds, shuffle=True, random_state=42)
        splits = ((train[a], train[b]) for a, b in cv.split(x.loc[train], train_y))

    def fit(rows):
        estimator = clone(pipeline)
        if tune_features:
            labels = y.loc[rows]
            inner_folds = min(3, len(rows) // 2)
            if task == "classification":
                inner_folds = min(inner_folds, int(labels.value_counts().min()))
            if inner_folds < 2:
                raise ValueError("Feature tuning needs more training rows per class or fewer outer folds.")
            splitter = (StratifiedKFold if task == "classification" else KFold)(
                inner_folds, shuffle=True, random_state=42
            )
            counts = sorted({max(1, x.shape[1] // 4), max(1, x.shape[1] // 2)})
            scoring = "balanced_accuracy" if task == "classification" else "neg_root_mean_squared_error"
            estimator = GridSearchCV(estimator, {"selectkbest__k": [*counts, "all"]},
                                     scoring=scoring, cv=splitter, error_score="raise", n_jobs=1)
        return estimator.fit(x.loc[rows], y.loc[rows])

    fold_rows = []
    for number, (fit_rows, score_rows) in enumerate(splits, start=1):
        if task == "classification" and y.loc[fit_rows].nunique() != train_y.nunique():
            raise ValueError(f"Fold {number} lacks a class in its training files.")
        estimator = fit(fit_rows)
        fold_rows.append({"Fold": number, "Training rows": len(fit_rows), "Validation rows": len(score_rows),
                          **({"Validation source": groups.loc[score_rows].iloc[0]} if holdout == "final_file" else {}),
                          **({"Selected features": estimator.best_params_["selectkbest__k"]} if tune_features else {}),
                          **_metrics(task, y.loc[score_rows], estimator.predict(x.loc[score_rows]))})
    fitted = fit(train)
    feature_search = pd.DataFrame()
    if tune_features:
        results = fitted.cv_results_
        feature_search = pd.DataFrame({
            "Selected features": results["param_selectkbest__k"],
            "Mean CV balanced accuracy" if task == "classification" else "Mean CV RMSE":
                results["mean_test_score"] * (1 if task == "classification" else -1),
            "Rank": results["rank_test_score"],
        }).sort_values("Rank", ignore_index=True)
        pipeline = fitted.best_estimator_
    else:
        pipeline = fitted
    predicted = pipeline.predict(x.loc[test])
    source_rows = groups.groupby(groups, sort=False).cumcount() + 1
    fitted_model = pipeline.steps[-1][1]
    coefficients = getattr(fitted_model, "coef_", None)
    importance = (np.abs(np.atleast_2d(coefficients)).mean(axis=0) if coefficients is not None
                  else getattr(fitted_model, "feature_importances_", None))
    feature_names = pipeline.named_steps["columntransformer"].get_feature_names_out()
    if tune_features:
        feature_names = feature_names[pipeline.named_steps["selectkbest"].get_support()]
    feature_ranks = pd.DataFrame()
    if importance is not None:
        feature_ranks = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance,
        }).sort_values("Importance", ascending=False, ignore_index=True)
    return {
        "summary": _metrics(task, y.loc[test], predicted),
        "folds": pd.DataFrame(fold_rows),
        "feature_ranks": feature_ranks,
        "feature_search": feature_search,
        "predictions": pd.DataFrame({
            "Combined row": np.asarray(test) + 1, "Source": groups.loc[test].to_numpy(),
            "Source row": source_rows.loc[test].to_numpy(),
            "Actual": y.loc[test].to_numpy(), "Predicted": predicted,
        }),
    }
