"""Reproducible table experiments with a reserved holdout."""
import csv
import importlib.util
from itertools import chain
from math import isfinite

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, explained_variance_score, f1_score,
    mean_absolute_error, mean_squared_error, median_absolute_error,
    precision_score, r2_score, recall_score, roc_auc_score, root_mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold, TimeSeriesSplit,
    cross_val_score, train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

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


def _search_parameters(pipeline):
    name, estimator = pipeline.steps[-1]
    options = estimator.get_params(deep=False)
    candidates = {
        "C": [0.1, 1.0, 10.0],
        "alpha": [0.1, 1.0, 10.0],
        "max_depth": [3, 6, 10],
        "n_neighbors": [3, 5, 9],
        "var_smoothing": [1e-10, 1e-9, 1e-8],
        "min_samples_leaf": [1, 4],
        "learning_rate": [0.03, 0.1],
    }
    return {f"{name}__{key}": values for key, values in candidates.items() if key in options}


def experiment_search_methods():
    methods = {None: "Use model defaults", "grid": "Grid search", "random": "Random search"}
    if importlib.util.find_spec("optuna") is not None:
        methods["bayesian"] = "Bayesian search (Optuna)"
    return methods


def _bayesian_search(estimator, parameters, x, y, *, splitter, scoring):
    import optuna

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=3),
    )
    measured = {}

    def objective(trial):
        choices = {key: trial.suggest_categorical(key, values) for key, values in parameters.items()}
        token = tuple(choices.values())
        if token not in measured:
            candidate = clone(estimator).set_params(**choices)
            scores = cross_val_score(candidate, x, y, cv=splitter, scoring=scoring, error_score="raise", n_jobs=1)
            measured[token] = scores.mean()
        return measured[token]

    study.optimize(objective, n_trials=12, show_progress_bar=False)
    scores = pd.DataFrame([dict(zip(parameters, token), Score=score) for token, score in measured.items()])
    return estimator.set_params(**study.best_params).fit(x, y), study.best_params, scores


def _metrics(task, actual, predicted, probability=None, positive=None):
    if task == "classification":
        metrics = {
            "Accuracy": accuracy_score(actual, predicted),
            "Balanced accuracy": balanced_accuracy_score(actual, predicted),
            "Macro F1": f1_score(actual, predicted, average="macro", zero_division=0),
            "Macro precision": precision_score(actual, predicted, average="macro", zero_division=0),
            "Macro recall": recall_score(actual, predicted, average="macro", zero_division=0),
        }
        if probability is not None and actual.nunique() == 2:
            binary = actual == positive
            metrics.update({"ROC AUC": roc_auc_score(binary, probability),
                            "Average precision": average_precision_score(binary, probability)})
        return metrics
    nonzero = actual != 0
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "MSE": mean_squared_error(actual, predicted),
        "Median absolute error": median_absolute_error(actual, predicted),
        "MAPE (%) on nonzero targets": (
            100 * np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero]))
            if nonzero.any() else np.nan
        ),
        "Explained variance": explained_variance_score(actual, predicted) if actual.nunique() > 1 else np.nan,
        "R²": r2_score(actual, predicted) if len(actual) >= 2 and actual.nunique() > 1 else np.nan,
    }


def _prepare_predictors(frame, columns, numeric):
    values = frame.loc[:, columns].copy()
    for column in columns:
        if column in numeric:
            converted = pd.to_numeric(values[column], errors="coerce")
            if (values[column].notna() & converted.isna()).any():
                raise ValueError(f"Predictor {column} requires numeric values.")
            values[column] = converted.astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            values[column] = values[column].map(lambda value: str(value) if pd.notna(value) else np.nan)
    return values


def predict_experiment(artifact, frame):
    """Apply a fitted experiment to new rows with the same input schema."""
    pipeline, columns, numeric, encoder, threshold = artifact
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Missing required predictors: {', '.join(map(str, missing))}")
    if frame.empty:
        raise ValueError("The prediction table contains no rows.")
    values = _prepare_predictors(frame, columns, numeric)
    predicted = pipeline.predict(values)
    scores = pd.DataFrame({"Source row": np.arange(1, len(values) + 1)})
    if encoder is not None:
        if len(encoder.classes_) == 2:
            probability = pipeline.predict_proba(values)[:, 1]
            scores[f"Probability ({encoder.classes_[1]})"] = probability
            if threshold is not None:
                predicted = (probability >= threshold).astype(int)
        predicted = encoder.inverse_transform(predicted)
    scores.insert(1, "Predicted", predicted)
    return scores


def _regression_surrogate(pipeline, training, validation):
    transform = clone(pipeline.named_steps["columntransformer"])
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=42)
    surrogate = make_pipeline(transform, tree)
    surrogate.fit(training, pipeline.predict(training))
    model_predictions = pipeline.predict(validation)
    fidelity = r2_score(model_predictions, surrogate.predict(validation)) if np.ptp(model_predictions) else np.nan
    rules = export_text(tree, feature_names=list(transform.get_feature_names_out()))
    return {"R² against model predictions": fidelity, "Rules": rules}


def _sampled_shapley(pipeline, training, validation):
    """Average marginal contributions over paired background rows and feature orders."""
    rng = np.random.default_rng(42)
    n_orders = 24
    indices = rng.integers(len(training), size=n_orders)
    background = training.iloc[indices].reset_index(drop=True)
    columns = list(training.columns)
    orders = np.stack([rng.permutation(len(columns)) for _ in range(n_orders)])
    baseline = pipeline.predict(background)
    records = []
    for row, values in zip(validation.index, validation.itertuples(index=False, name=None)):
        perturbed = background.copy()
        contributions = np.zeros((n_orders, len(columns)))
        previous = baseline
        for step in range(len(columns)):
            added = orders[:, step]
            for index in np.unique(added):
                perturbed.iloc[np.flatnonzero(added == index), index] = values[index]
            prediction = pipeline.predict(perturbed)
            contributions[np.arange(n_orders), added] = prediction - previous
            previous = prediction
        records.extend({
            "Combined row": int(row) + 1, "Predictor": column, "Contribution": contribution,
            "Baseline": baseline.mean(), "Prediction": previous.mean(),
        } for column, contribution in zip(columns, contributions.mean(axis=0)))
    return pd.DataFrame(records)


def run_experiment(frame, groups, *, target, task, model, holdout, folds, recipe=None,
                   tune_features=False, explain=False, search=None, tune_threshold=False, local_explanations=False):
    """Fit preprocessing separately in each fold and score the untouched holdout."""
    if task not in {"classification", "regression"} or holdout not in {"random", "final_file"}:
        raise ValueError("Choose a supported task and holdout.")
    if folds < 2 or len(frame) != len(groups):
        raise ValueError("Use at least two folds and supply a source for every row.")
    if search not in experiment_search_methods():
        raise ValueError("Choose a supported parameter search.")
    if (tune_features or search) and holdout == "final_file" and task == "classification":
        raise ValueError("Use a random holdout for classification tuning.")
    if recipe not in {None, "heart_failure"}:
        raise ValueError("Choose a supported feature recipe.")
    if recipe == "heart_failure" and task != "classification":
        raise ValueError("The heart failure recipe requires classification.")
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
    x = _prepare_predictors(x, x.columns, set(numeric))
    if local_explanations and (task != "regression" or not explain or x.shape[1] > 32):
        raise ValueError("Local Shapley explanations require regression with up to 32 predictors and explanations enabled.")
    preprocessing = ColumnTransformer([
        ("number", make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler()), make_column_selector(dtype_include="number")),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                                   OneHotEncoder(handle_unknown="ignore")), make_column_selector(dtype_exclude="number")),
    ])
    catalog = model_catalog(task)
    names = _model_names(task, catalog)
    candidates = [model] if isinstance(model, str) else list(dict.fromkeys(model))
    if not candidates or any(candidate not in names for candidate in candidates):
        raise ValueError("Choose an available model.")
    recipe_steps = [HeartFailureFeatures()] if recipe == "heart_failure" else []
    score = f_classif if task == "classification" else f_regression
    selection = [SelectKBest(score_func=score)] if tune_features else []
    if holdout == "final_file":
        train = y.index[groups.loc[y.index] != groups.iloc[-1]]
        test = y.index[groups.loc[y.index] == groups.iloc[-1]]
    else:
        train, test = train_test_split(y.index.to_numpy(), test_size=0.2, random_state=42,
                                      stratify=y if task == "classification" else None)
    if len(test) < 2 or not len(train):
        raise ValueError("The split needs training rows and at least two labeled holdout rows.")
    label_encoder = None
    if task == "classification":
        label_encoder = LabelEncoder().fit(y.loc[train])
        if not y.isin(label_encoder.classes_).all():
            raise ValueError("The holdout contains a class absent from the training rows.")
        y = pd.Series(label_encoder.transform(y), index=y.index)
    train_y = y.loc[train]
    if tune_threshold and (task != "classification" or train_y.nunique() != 2):
        raise ValueError("Threshold tuning requires binary classification.")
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

    splits = list(splits)
    if any(len(fit_rows) < 2 or not len(score_rows) for fit_rows, score_rows in splits):
        raise ValueError("Each fold needs at least two training rows and one validation row.")

    def fit(rows, pipeline):
        estimator = clone(pipeline)
        parameters = _search_parameters(pipeline) if search else {}
        if tune_features:
            counts = sorted({max(1, x.shape[1] // 4), max(1, x.shape[1] // 2)})
            parameters["selectkbest__k"] = [*counts, "all"]
        if parameters:
            labels = y.loc[rows]
            inner_folds = min(3, len(rows) // 2)
            if task == "classification":
                inner_folds = min(inner_folds, int(labels.value_counts().min()))
            if inner_folds < 2:
                raise ValueError("Nested tuning needs more training rows per class or fewer outer folds.")
            if holdout == "final_file":
                splitter = TimeSeriesSplit(inner_folds)
            else:
                splitter = (StratifiedKFold if task == "classification" else KFold)(
                    inner_folds, shuffle=True, random_state=42
                )
            neighbors = parameters.get("kneighborsclassifier__n_neighbors",
                                       parameters.get("kneighborsregressor__n_neighbors"))
            if neighbors is not None:
                minimum_fit_rows = min(len(fit_index) for fit_index, _ in splitter.split(x.loc[rows], labels))
                neighbors[:] = [k for k in neighbors if k <= minimum_fit_rows] or [1]
            scoring = "balanced_accuracy" if task == "classification" else "neg_root_mean_squared_error"
            options = dict(scoring=scoring, cv=splitter, error_score="raise", n_jobs=1)
            if search == "bayesian":
                return _bayesian_search(estimator, parameters, x.loc[rows], labels, splitter=splitter, scoring=scoring)
            if search == "random":
                combinations = np.prod([len(values) for values in parameters.values()])
                estimator = RandomizedSearchCV(estimator, parameters, n_iter=min(8, int(combinations)),
                                               random_state=42, **options)
            else:
                estimator = GridSearchCV(estimator, parameters, **options)
            search_result = estimator.fit(x.loc[rows], labels)
            scored = pd.DataFrame(search_result.cv_results_["params"])
            scored["Score"] = search_result.cv_results_["mean_test_score"]
            return search_result.best_estimator_, search_result.best_params_, scored
        return estimator.fit(x.loc[rows], y.loc[rows]), {}, pd.DataFrame()

    for number, (fit_rows, _) in enumerate(splits, start=1):
        if task == "classification" and y.loc[fit_rows].nunique() != train_y.nunique():
            raise ValueError(f"Fold {number} lacks a class in its training files.")
    ranking_metric = "Balanced accuracy" if task == "classification" else "RMSE"
    evaluations = []
    for candidate in candidates:
        transform = clone(preprocessing)
        if names[candidate] in {"Hist Gradient Boosting", "Naive Bayes"}:
            transform.set_params(sparse_threshold=0)
        pipeline = make_pipeline(*recipe_steps, transform, *selection, catalog[names[candidate]])
        fold_rows = []
        validation_probabilities = []
        validation_labels = []
        for number, (fit_rows, score_rows) in enumerate(splits, start=1):
            estimator, parameters, _ = fit(fit_rows, pipeline)
            probability = positive = None
            if task == "classification" and train_y.nunique() == 2:
                positive = estimator.classes_[1]
                probability = estimator.predict_proba(x.loc[score_rows])[:, 1]
                if tune_threshold:
                    validation_probabilities.extend(probability)
                    validation_labels.extend(y.loc[score_rows] == positive)
            fold_rows.append({
                "Model": candidate, "Fold": number, "Training rows": len(fit_rows),
                "Validation rows": len(score_rows),
                **({"Validation source": groups.loc[score_rows].iloc[0]} if holdout == "final_file" else {}),
                **({"Selected features": parameters["selectkbest__k"]} if tune_features else {}),
                **_metrics(task, y.loc[score_rows], estimator.predict(x.loc[score_rows]), probability, positive),
            })
        scores = pd.DataFrame(fold_rows)
        threshold = None
        if tune_threshold:
            if len(set(validation_labels)) != 2:
                raise ValueError("Threshold tuning needs both classes in the validation folds.")
            probabilities = np.asarray(validation_probabilities)
            threshold = max(
                np.linspace(0.05, 0.95, 19),
                key=lambda cutoff: (balanced_accuracy_score(validation_labels, probabilities >= cutoff),
                                    -abs(cutoff - 0.5)),
            )
        evaluations.append((scores[ranking_metric].mean(), candidate, pipeline, scores, threshold))
    evaluations.sort(key=lambda item: item[0], reverse=task == "classification")
    _, winner, pipeline, _, threshold = evaluations[0]
    pipeline, best_parameters, search_scores = fit(train, pipeline)
    feature_search = pd.DataFrame()
    if not search_scores.empty:
        score_name = "Mean CV balanced accuracy" if task == "classification" else "Mean CV RMSE"
        search_scores = search_scores.sort_values("Score", ascending=False, ignore_index=True).rename(
            columns={"Score": score_name}
        )
        search_scores[score_name] *= 1 if task == "classification" else -1
        search_scores["Rank"] = search_scores[score_name].rank(method="min", ascending=task == "regression").astype(int)
        if tune_features:
            feature_search = search_scores.loc[:, ["selectkbest__k", score_name, "Rank"]].rename(
                columns={"selectkbest__k": "Selected features"}
            )
    predicted = pipeline.predict(x.loc[test])
    probability = positive = None
    if task == "classification" and len(pipeline.classes_) == 2:
        positive = pipeline.classes_[1]
        probability = pipeline.predict_proba(x.loc[test])[:, 1]
        if threshold is not None:
            predicted = np.where(probability >= threshold, positive, pipeline.classes_[0])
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
    predictions = pd.DataFrame({
        "Combined row": np.asarray(test) + 1, "Source": groups.loc[test].to_numpy(),
        "Source row": source_rows.loc[test].to_numpy(),
        "Actual": y.loc[test].to_numpy(), "Predicted": predicted,
    })
    if label_encoder is not None:
        predictions["Actual"] = label_encoder.inverse_transform(predictions["Actual"])
        predictions["Predicted"] = label_encoder.inverse_transform(predictions["Predicted"])
    else:
        predictions["Residual"] = predictions["Actual"] - predictions["Predicted"]
    positive_label = label_encoder.classes_[positive] if positive is not None else None
    if probability is not None:
        predictions[f"Probability ({positive_label})"] = probability
    summary = _metrics(task, y.loc[test], predicted, probability, positive)
    if task == "regression":
        baseline_rmse = root_mean_squared_error(y.loc[test], np.full(len(test), train_y.mean()))
        summary["Training-mean baseline RMSE"] = baseline_rmse
        summary["RMSE skill"] = 1 - summary["RMSE"] / baseline_rmse if baseline_rmse else np.nan
    else:
        majority = np.full(len(test), train_y.mode().iloc[0])
        summary["Training-majority baseline accuracy"] = accuracy_score(y.loc[test], majority)
    permutation = pd.DataFrame()
    dependence = pd.DataFrame()
    individual_effects = pd.DataFrame()
    shapley = pd.DataFrame()
    surrogate = None
    if explain:
        sample = x.loc[test].sample(n=min(len(test), 1000), random_state=42)
        scoring = "balanced_accuracy" if task == "classification" else "neg_root_mean_squared_error"
        if threshold is not None:
            def scoring(estimator, values, labels):
                return balanced_accuracy_score(labels, estimator.predict_proba(values)[:, 1] >= threshold)
        measured = permutation_importance(
            pipeline, sample, y.loc[sample.index], scoring=scoring,
            n_repeats=3, random_state=42, n_jobs=1,
        )
        permutation = pd.DataFrame({
            "Predictor": x.columns, "Mean score decrease": measured.importances_mean,
            "Standard deviation": measured.importances_std,
        }).sort_values("Mean score decrease", ascending=False, ignore_index=True)
        if task == "regression":
            background = sample.head(200)
            training_sample = x.loc[train].sample(n=min(2000, len(train)), random_state=42)
            surrogate = _regression_surrogate(pipeline, training_sample, sample)
            if local_explanations:
                shapley = _sampled_shapley(pipeline, training_sample, sample.head(12))
            selected = [name for name in permutation["Predictor"] if name in numeric][:3]
            profiles, traces = [], []
            for feature in selected:
                values = x.loc[train, feature].dropna().quantile(np.linspace(0.05, 0.95, 15)).dropna().unique()
                for value in values:
                    responses = pipeline.predict(background.assign(**{feature: value}))
                    profiles.append({"Predictor": feature, "Value": value, "Mean prediction": responses.mean()})
                    traces.extend({"Predictor": feature, "Value": value, "Combined row": int(row) + 1,
                                   "Prediction": response}
                                  for row, response in zip(background.index[:12], responses[:12]))
            dependence = pd.DataFrame(profiles)
            individual_effects = pd.DataFrame(traces)
    return {
        "winner": winner,
        "artifact": (pipeline, x.columns.tolist(), set(numeric), label_encoder, threshold),
        "threshold": threshold,
        "positive_class": positive_label,
        "best_parameters": best_parameters,
        "parameter_search": search_scores,
        "leaderboard": pd.DataFrame([
            {"Model": candidate, f"Mean CV {ranking_metric}": score,
             "Fold standard deviation": scores[ranking_metric].std()}
            for score, candidate, _, scores, _ in evaluations
        ]),
        "permutation": permutation,
        "dependence": dependence,
        "individual_effects": individual_effects,
        "surrogate": surrogate,
        "shapley": shapley,
        "summary": summary,
        "folds": pd.concat([scores for _, _, _, scores, _ in evaluations], ignore_index=True),
        "feature_ranks": feature_ranks,
        "feature_search": feature_search,
        "predictions": predictions,
    }
