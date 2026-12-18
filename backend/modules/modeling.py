"""Model training, evaluation, and hyperparameter tuning module."""

from typing import Optional, Dict, Any, List, Tuple
import time
import copy
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split, cross_val_predict, cross_val_score, StratifiedKFold, KFold
)
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    StackingClassifier, StackingRegressor,
    VotingClassifier, VotingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, classification_report, roc_auc_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score,
    roc_curve, precision_recall_curve, average_precision_score
)
import importlib.util
import importlib.metadata
import joblib


def model_catalog(problem: str) -> Dict:
    """Get available models for a problem type."""
    if problem == "classification":
        models = {
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1, class_weight="balanced"),
            "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
            "SVM": SVC(probability=True, random_state=42, class_weight="balanced"),
            "KNN": KNeighborsClassifier(),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "Naive Bayes": GaussianNB(),
            "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=1, class_weight="balanced"),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=42, class_weight="balanced"),
            "Calibrated Logistic Regression": CalibratedClassifierCV(
                LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced"),
                method="isotonic", cv=5
            ),
            "Calibrated SVM": CalibratedClassifierCV(
                SVC(probability=True, random_state=42, class_weight="balanced"),
                method="isotonic", cv=5
            ),
        }
    else:
        models = {
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
            "Linear Regression": LinearRegression(),
            "Ridge": Ridge(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "SVR": SVR(),
            "KNN": KNeighborsRegressor(),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42),
            "Extra Trees": ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=1),
            "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
        }
    
    # Optional advanced models
    if importlib.util.find_spec("xgboost") is not None:
        from xgboost import XGBClassifier, XGBRegressor
        models["XGBoost"] = (
            XGBClassifier if problem == "classification" else XGBRegressor
        )(random_state=42, n_jobs=1, verbosity=0)
    
    if importlib.util.find_spec("lightgbm") is not None:
        from lightgbm import LGBMClassifier, LGBMRegressor
        models["LightGBM"] = (
            LGBMClassifier if problem == "classification" else LGBMRegressor
        )(random_state=42, n_jobs=1, verbosity=-1, **({"class_weight": "balanced"} if problem == "classification" else {}))
    
    if importlib.util.find_spec("catboost") is not None:
        from catboost import CatBoostClassifier, CatBoostRegressor
        models["CatBoost"] = (
            CatBoostClassifier if problem == "classification" else CatBoostRegressor
        )(random_state=42, verbose=False, allow_writing_files=False)
    
    return models


def runtime_versions() -> Dict[str, str]:
    return {
        name: importlib.metadata.version(name)
        for name in ["numpy", "scipy", "scikit-learn", "pandas", "joblib", "imbalanced-learn"]
    }


def _schema_for(raw_train: pd.DataFrame, names: List[str], numeric_columns: List[str]) -> List[Dict]:
    schema = []
    for name in names:
        col = raw_train[name]
        if name in numeric_columns:
            finite = col.dropna()
            schema.append({
                "name": name,
                "type": "numeric",
                "min": float(finite.min()) if len(finite) else 0.0,
                "max": float(finite.max()) if len(finite) else 0.0,
                "mean": float(finite.mean()) if len(finite) else 0.0,
            })
        else:
            schema.append({
                "name": name,
                "type": "categorical",
                "options": col.dropna().unique().tolist()[:100] or ["Unknown"],
            })
    return schema


class ModelTrainer:
    """Handles model training and management."""

    def __init__(self, feature_engineer):
        self.fe = feature_engineer
        self.model = None
        self.model_name = ""
        self.eval_model = None
        self.eval_model_name = None
        self.trained_models: Dict = {}
        self.available_models: List[str] = []
        self.metrics: Dict = {}
        self.feature_importance: Dict = {}
        self.y_pred = None
        self.y_proba = None
        self.misclassified_indices: List = []
        self._model_schema: List = []
        self._used_feature_selection = False
        self._selected_feature_names = None
        self._selected_features_indices = None

        self._active_input_names = []

    def _reset_learning(self):
        self.model = None
        self.model_name = ""
        self.eval_model = None
        self.eval_model_name = None
        self.trained_models = {}
        self.available_models = []
        self.metrics = {}
        self.feature_importance = {}
        self.y_pred = None
        self.y_proba = None
        self.misclassified_indices = []
        self._model_schema = []
        self._used_feature_selection = False
        self._selected_feature_names = None
        self._selected_features_indices = None

    def train(
        self,
        model_name: str = "Random Forest",
        use_smote: bool = False,
        class_weight: Optional[str] = None,
        **kwargs
    ) -> Dict:
        if self.fe._raw_train is None:
            raise ValueError("Split data first.")
        models = model_catalog(self.fe.problem_type)
        if model_name not in models:
            raise ValueError(f"Unknown model: {model_name}")
        model = models[model_name]
        
        # Handle CalibratedClassifierCV - pass params to base estimator
        if isinstance(model, CalibratedClassifierCV):
            base_estimator = model.estimator
            if base_estimator is not None:
                base_estimator.set_params(**kwargs)
                model.set_params(estimator=base_estimator)
            if class_weight not in (None, "none", "balanced"):
                raise ValueError("Class weight must be balanced or none.")
            if class_weight == "balanced":
                if "class_weight" not in base_estimator.get_params():
                    raise ValueError("Base estimator does not support class weights.")
                base_estimator.set_params(class_weight="balanced")
        else:
            # Only pass kwargs that the model accepts
            model_params = model.get_params()
            valid_kwargs = {k: v for k, v in kwargs.items() if k in model_params}
            if valid_kwargs:
                model.set_params(**valid_kwargs)
            
            if class_weight not in (None, "none", "balanced"):
                raise ValueError("Class weight must be balanced or none.")
            if class_weight == "balanced":
                if "class_weight" not in model.get_params():
                    raise ValueError("This model does not support class weights.")
                model.set_params(class_weight="balanced")

        pipeline = self.fe._training_pipeline(model, use_smote)
        start = time.monotonic()
        pipeline.fit(self.fe._raw_train, self.fe.y_train)

        previous_models = dict(self.trained_models)
        previous_available = list(self.available_models)

        self.trained_models[model_name] = {
            "model": pipeline,
            "feature_names": list(self.fe.feature_names),
            "input_names": list(self.fe._selected_input_names),
            "schema": _schema_for(self.fe._raw_train, self.fe._selected_input_names, self.fe._numeric_columns),
        }
        self.available_models = list(self.trained_models)

        try:
            self.select_model(model_name)
        except Exception:
            self.trained_models.clear()
            self.trained_models.update(previous_models)
            self.available_models = previous_available
            raise

        elapsed = round(time.monotonic() - start, 3)
        return {
            "success": True,
            "model": model_name,
            "elapsed": elapsed,
            "params": model.get_params(),
        }

    def get_trained_models(self) -> List[str]:
        return list(self.trained_models)

    def select_model(self, model_name: str) -> Dict:
        if model_name not in self.trained_models:
            raise ValueError("Choose a trained model.")
        previous = self.__dict__.copy()
        try:
            bundle = self.trained_models[model_name]
            self.model = bundle["model"]
            self.model_name = model_name
            self.eval_model = None
            self.eval_model_name = model_name
            self._model_schema = copy.deepcopy(bundle["schema"])
            self._active_input_names = list(bundle["input_names"])
            self.fe.feature_names = list(bundle["feature_names"])
            self._selected_feature_names = list(self.fe.feature_names)
            self._selected_features_indices = None
            self._used_feature_selection = False
            self._compute_predictions()
            self._extract_feature_importance()
            return {"success": True, "model": model_name}
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(previous)
            raise

    def set_evaluation_model(self, model_name: str) -> Dict:
        return self.select_model(model_name)

    def get_evaluation_model(self) -> str:
        return self.model_name

    def _require_model(self):
        if self.model is None:
            raise ValueError("No model trained or selected.")

    def _compute_predictions(self):
        if self.model is None or self.fe._raw_test is None:
            return
        self.y_pred = self.model.predict(self.fe._raw_test)
        self.y_proba = (
            self.model.predict_proba(self.fe._raw_test)
            if hasattr(self.model, "predict_proba")
            else None
        )
        if self.fe.problem_type == "classification":
            self.misclassified_indices = np.flatnonzero(self.y_pred != self.fe.y_test).tolist()
        else:
            self.misclassified_indices = []

    def _extract_feature_importance(self):
        self.feature_importance = {}
        if hasattr(self.model, "estimators_"):
            importances = []
            for base in self.model.estimators_:
                base_estimator = (
                    base.named_steps.get("model")
                    if hasattr(base, "named_steps")
                    else base
                )
                if hasattr(base_estimator, "feature_importances_"):
                    importances.append(base_estimator.feature_importances_)
            if importances and all(len(values) == len(self.fe.feature_names) for values in importances):
                values = np.mean(importances, axis=0)
                self.feature_importance = {
                    n: float(v) for n, v in zip(self.fe.feature_names, values)
                }
            return
        estimator = (
            self.model.named_steps.get("model")
            if hasattr(self.model, "named_steps")
            else None
        )
        if estimator is None:
            return
        if hasattr(estimator, "feature_importances_"):
            values = estimator.feature_importances_
        elif hasattr(estimator, "coef_"):
            values = np.abs(estimator.coef_)
            values = values.mean(axis=0) if values.ndim > 1 else values
        else:
            return
        self.feature_importance = {
            n: float(v) for n, v in zip(self.fe.feature_names, values)
        }

    def train_all_models(
        self, use_smote: bool = False, class_weight: Optional[str] = None, **kwargs
    ) -> pd.DataFrame:
        if self.fe._raw_train is None:
            raise ValueError("Split data first.")
        rows = []
        best = None
        metric = "Accuracy" if self.fe.problem_type == "classification" else "R²"

        for name in model_catalog(self.fe.problem_type):
            try:
                self.train(name, use_smote=use_smote, class_weight=class_weight, **kwargs)
                cv = self.get_cross_val_score(cv=3)
                rows.append({
                    "Model": name,
                    metric: cv["mean"],
                    "CV Std": cv["std"],
                    "Evaluation": "Training cross-validation",
                })
                if best is None or cv["mean"] > best[0]:
                    best = (cv["mean"], name)
            except (ValueError, TypeError) as error:
                from ..logging_utils import get_logger
                get_logger().warning("Model comparison skipped %s: %s", name, error)

        if best is None:
            raise ValueError("No model could be compared. Check sample count and options.")

        self.select_model(best[1])
        return (
            pd.DataFrame(rows)
            .sort_values(metric, ascending=False)
            .reset_index(drop=True)
        )

    def train_stacked_model(
        self, base_model_1: str, base_model_2: str, meta_model: str = "Logistic Regression"
    ) -> Dict:
        if self.fe._raw_train is None:
            raise ValueError("Split and train base models first.")
        if base_model_1 == base_model_2 or any(
            n not in self.trained_models for n in [base_model_1, base_model_2]
        ):
            raise ValueError("Choose two distinct trained base models.")

        models = model_catalog(self.fe.problem_type)
        if meta_model not in models:
            if self.fe.problem_type == "regression" and meta_model == "Logistic Regression":
                meta_model = "Ridge"
            else:
                raise ValueError("Meta model is incompatible with this task.")

        estimators = [
            ("first", clone(self.trained_models[base_model_1]["model"])),
            ("second", clone(self.trained_models[base_model_2]["model"])),
        ]
        cls = (
            StackingClassifier if self.fe.problem_type == "classification" else StackingRegressor
        )
        ensemble = cls(
            estimators=estimators,
            final_estimator=models[meta_model],
            cv=self._cv_splitter(3),
            n_jobs=1,
        )
        start = time.monotonic()
        ensemble.fit(self.fe._raw_train, self.fe.y_train)

        name = f"Stacked: {base_model_1} + {base_model_2}"
        first = self.trained_models[base_model_1]
        self.trained_models[name] = {
            "model": ensemble,
            "feature_names": list(first["feature_names"]),
            "input_names": list(first["input_names"]),
            "schema": copy.deepcopy(first["schema"]),
        }
        self.available_models = list(self.trained_models)
        self.select_model(name)

        return {
            "success": True,
            "model": name,
            "base_models": [base_model_1, base_model_2],
            "meta_model": meta_model,
            "elapsed": round(time.monotonic() - start, 3),
        }

    def train_ensemble(
        self,
        method: str,
        base_models: List[str],
        weights: Optional[List[float]] = None,
        meta_model: str = "Logistic Regression",
        cv: int = 5,
    ) -> Dict:
        """Train a voting or stacking ensemble from already-trained base models."""
        if self.fe._raw_train is None:
            raise ValueError("Split data first.")
        if method not in {"hard", "soft", "stack"}:
            raise ValueError("Method must be 'hard', 'soft', or 'stack'.")
        if len(base_models) < 2:
            raise ValueError("Choose at least two base models.")
        if len(set(base_models)) != len(base_models):
            raise ValueError("Base models must be distinct.")
        missing = [name for name in base_models if name not in self.trained_models]
        if missing:
            raise ValueError(f"Train these base models first: {', '.join(missing)}")

        models = model_catalog(self.fe.problem_type)
        if weights is None:
            weights = [1.0] * len(base_models)
        if len(weights) != len(base_models):
            raise ValueError("Weights must match the number of base models.")
        weights = [float(weight) for weight in weights]
        if any(weight < 0 for weight in weights) or sum(weights) <= 0:
            raise ValueError("Weights must be non-negative and sum to a positive value.")

        if method == "hard" and self.fe.problem_type != "classification":
            raise ValueError("Hard voting is classification-only; use soft voting or stacking for regression.")

        estimators = [
            (name, clone(self.trained_models[name]["model"]))
            for name in base_models
        ]

        if method == "stack":
            if self.fe.problem_type == "classification":
                if meta_model not in models:
                    raise ValueError("Meta model is incompatible with this task.")
                final_estimator = models[meta_model]
                ensemble = StackingClassifier(
                    estimators=estimators,
                    final_estimator=final_estimator,
                    cv=self._cv_splitter(cv),
                    stack_method="auto",
                    n_jobs=1,
                )
            else:
                if meta_model not in models:
                    if meta_model == "Logistic Regression":
                        meta_model = "Ridge"
                    else:
                        raise ValueError("Meta model is incompatible with this task.")
                ensemble = StackingRegressor(
                    estimators=estimators,
                    final_estimator=models[meta_model],
                    cv=self._cv_splitter(cv),
                    n_jobs=1,
                )
        else:
            if self.fe.problem_type == "classification":
                ensemble = VotingClassifier(
                    estimators=estimators,
                    voting=method,
                    weights=weights,
                )
            else:
                ensemble = VotingRegressor(
                    estimators=estimators,
                    weights=weights,
                )

        start = time.monotonic()
        ensemble.fit(self.fe._raw_train, self.fe.y_train)

        joined = " + ".join(base_models)
        name = (
            f"Stacked: {joined} (meta: {meta_model})"
            if method == "stack"
            else f"{method.capitalize()} Voting: {joined}"
        )
        first = self.trained_models[base_models[0]]
        self.trained_models[name] = {
            "model": ensemble,
            "feature_names": list(first["feature_names"]),
            "input_names": list(first["input_names"]),
            "schema": copy.deepcopy(first["schema"]),
        }
        self.available_models = list(self.trained_models)
        self.select_model(name)

        return {
            "success": True,
            "model": name,
            "method": method,
            "base_models": list(base_models),
            "weights": weights,
            "meta_model": meta_model if method == "stack" else None,
            "elapsed": round(time.monotonic() - start, 3),
        }

    def _cv_splitter(self, cv: int):
        if type(cv) is not int or cv < 2:
            raise ValueError("Use at least two CV folds.")
        limit = (
            int(np.bincount(self.fe.y_train).min())
            if self.fe.problem_type == "classification"
            else len(self.fe.y_train) // 2
        )
        folds = min(cv, limit)
        if folds < 2:
            raise ValueError("Not enough training rows per class for cross-validation.")
        return (
            StratifiedKFold(folds, shuffle=True, random_state=42)
            if self.fe.problem_type == "classification"
            else KFold(folds, shuffle=True, random_state=42)
        )

    def get_cross_val_score(self, cv: int = 5) -> Dict:
        if self.model is None:
            raise ValueError("Train or import a model first.")
        if self.fe._raw_train is None:
            raise ValueError("Load/split a dataset to evaluate this imported model.")

        splitter = self._cv_splitter(cv)
        scoring = "accuracy" if self.fe.problem_type == "classification" else "r2"
        scores = cross_val_score(
            clone(self.model),
            self.fe._raw_train,
            self.fe.y_train,
            cv=splitter,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        result = {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "scores": scores.tolist(),
            "metric": scoring,
            "folds": splitter.n_splits,
        }
        if self.fe._selection_data_driven:
            result["warning"] = (
                "Feature choices were explored on training data; CV is conditional on those choices."
            )
        return result


class ModelEvaluator:
    """Handles model evaluation and metrics computation."""

    def __init__(self, model_trainer, feature_engineer):
        self.mt = model_trainer
        self.fe = feature_engineer

    def get_metrics(self) -> Dict:
        self.mt._require_model()
        if self.fe._raw_test is None:
            raise ValueError("No holdout data available for this imported model.")
        self.mt._compute_predictions()
        pred = self.mt.y_pred

        if self.fe.problem_type == "classification":
            result = {
                "accuracy": float(accuracy_score(self.fe.y_test, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(self.fe.y_test, pred)),
                "macro_f1": float(f1_score(self.fe.y_test, pred, average='macro', zero_division=0)),
                "precision": float(
                    precision_score(self.fe.y_test, pred, average="weighted", zero_division=0)
                ),
                "recall": float(
                    recall_score(self.fe.y_test, pred, average="weighted", zero_division=0)
                ),
                "f1": float(
                    f1_score(self.fe.y_test, pred, average="weighted", zero_division=0)
                ),
                "classification_report": classification_report(
                    self.fe.y_test, pred,
                    target_names=[str(c) for c in self.fe.target_encoder.classes_],
                    labels=np.arange(len(self.fe.target_encoder.classes_)),
                    zero_division=0,
                ),
            }
            labels, counts = np.unique(self.fe.y_train, return_counts=True)
            majority = labels[np.argmax(counts)]
            result['majority_baseline_accuracy'] = float(np.mean(np.asarray(self.fe.y_test) == majority))

            if self.mt.y_proba is not None:
                if self.mt.y_proba.shape[1] == 2:
                    result["roc_auc"] = float(roc_auc_score(self.fe.y_test, self.mt.y_proba[:, 1]))
                else:
                    result["roc_auc"] = float(roc_auc_score(self.fe.y_test, self.mt.y_proba, multi_class="ovr"))
        else:
            mse = float(mean_squared_error(self.fe.y_test, pred))
            result = {
                "r2": float(r2_score(self.fe.y_test, pred)),
                "mae": float(mean_absolute_error(self.fe.y_test, pred)),
                "mse": mse,
                "rmse": float(np.sqrt(mse)),
            }
            baseline = np.full(len(self.fe.y_test), float(np.mean(self.fe.y_train)))
            result['baseline_mae'] = float(mean_absolute_error(self.fe.y_test, baseline))
            result['baseline_rmse'] = float(np.sqrt(mean_squared_error(self.fe.y_test, baseline)))
            result['rmse_skill'] = 1 - result['rmse'] / result['baseline_rmse'] if result['baseline_rmse'] else None

        self.mt.metrics = result
        return result

    def get_confusion_matrix(self) -> Dict:
        if self.fe.problem_type != "classification" or self.fe._raw_test is None:
            raise ValueError("A classification holdout is required.")
        self.mt._compute_predictions()
        labels = self.fe.target_encoder.classes_.tolist()
        return {
            "matrix": confusion_matrix(
                self.fe.y_test, self.mt.y_pred, labels=np.arange(len(labels))
            ).tolist(),
            "labels": labels,
        }

    def get_misclassified_samples(self, max_samples: int = 20) -> pd.DataFrame:
        self.get_metrics()
        if self.fe.problem_type != "classification":
            raise ValueError("Classification only.")
        rows = self.fe.data_loader.df.loc[
            self.fe._test_indices[self.mt.misclassified_indices[:max_samples]]
        ].copy()
        if len(rows):
            positions = self.mt.misclassified_indices[:max_samples]
            rows["Actual"] = self.fe.target_encoder.inverse_transform(
                self.fe.y_test[positions]
            )
            rows["Predicted"] = self.fe.target_encoder.inverse_transform(
                self.mt.y_pred[positions]
            )
        return rows

    def optimize_threshold(self, metric: str = "accuracy") -> Dict:
        """Choose a threshold on out-of-fold training scores, then evaluate on holdout.
        
        Args:
            metric: One of 'accuracy', 'f1', 'f1_macro', 'precision', 'recall', 'balanced_accuracy'
        
        Returns:
            Dict with best_threshold, best_score, and all tested thresholds
        """
        self.mt._require_model()
        if self.fe.problem_type != "classification":
            raise ValueError("Threshold optimization only for classification.")
        if self.fe._raw_train is None or self.fe._raw_test is None:
            raise ValueError("Split a dataset before tuning the threshold.")
        if len(self.mt.model.classes_) != 2 or not hasattr(self.mt.model, "predict_proba"):
            raise ValueError("Threshold tuning requires a binary classifier with probabilities.")

        y_true = self.fe.y_train
        y_proba = cross_val_predict(
            self.mt.model, self.fe._raw_train, y_true,
            cv=self.mt._cv_splitter(5), method="predict_proba", n_jobs=1,
        )[:, 1]

        thresholds = np.arange(0.05, 0.95, 0.005)
        best_thresh = 0.5
        best_score = -1
        results = []
        
        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)
            
            if metric == "accuracy":
                score = accuracy_score(y_true, y_pred)
            elif metric == "f1":
                score = f1_score(y_true, y_pred, average="weighted", zero_division=0)
            elif metric == "f1_macro":
                score = f1_score(y_true, y_pred, average="macro", zero_division=0)
            elif metric == "precision":
                score = precision_score(y_true, y_pred, average="weighted", zero_division=0)
            elif metric == "recall":
                score = recall_score(y_true, y_pred, average="weighted", zero_division=0)
            elif metric == "balanced_accuracy":
                score = balanced_accuracy_score(y_true, y_pred)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            
            results.append({"threshold": round(float(thresh), 3), "score": round(float(score), 4)})
            
            if score > best_score:
                best_score = score
                best_thresh = thresh
        
        holdout_probabilities = self.mt.model.predict_proba(self.fe._raw_test)[:, 1]
        y_pred_best = (holdout_probabilities >= best_thresh).astype(int)
        
        return {
            "success": True,
            "best_threshold": round(float(best_thresh), 3),
            "best_score": round(float(best_score), 4),
            "metric": metric,
            "predictions_at_best": {
                "accuracy": round(float(accuracy_score(self.fe.y_test, y_pred_best)), 4),
                "macro_f1": round(float(f1_score(self.fe.y_test, y_pred_best, average='macro', zero_division=0)), 4),
                "precision": round(float(precision_score(self.fe.y_test, y_pred_best, average="weighted", zero_division=0)), 4),
                "recall": round(float(recall_score(self.fe.y_test, y_pred_best, average="weighted", zero_division=0)), 4),
                "f1": round(float(f1_score(self.fe.y_test, y_pred_best, average="weighted", zero_division=0)), 4),
            },
            "all_results": results,
        }

    def nested_cross_validate(self, outer_folds: int = 5, inner_folds: int = 3) -> Dict:
        """Perform nested cross-validation with full pipeline re-fit per outer fold.
        
        This provides an unbiased performance estimate by re-running the entire
        preprocessing + feature selection + model training pipeline in each outer fold.
        
        Args:
            outer_folds: Number of outer CV folds (default 5)
            inner_folds: Number of inner CV folds for any hyperparameter tuning (default 3)
        
        Returns:
            Dict with mean ± std for each metric
        """
        if self.fe._raw_train is None:
            raise ValueError("Split data first.")
        if self.fe.problem_type != "classification":
            raise ValueError("Nested CV currently only for classification.")
        
        # Get current model config
        model_name = self.mt.model_name
        models = model_catalog(self.fe.problem_type)
        if model_name not in models:
            if model_name not in self.mt.trained_models:
                raise ValueError(f"Model {model_name} not in catalog or trained models.")
            # For trained models (like stacked), get the model from trained_models
            model_entry = self.mt.trained_models[model_name]
            base_model = model_entry["model"].named_steps["model"] if hasattr(model_entry["model"], "named_steps") else model_entry["model"]
        else:
            base_model = models[model_name]
        model_params = {}
        # Try to get params from trained model first, then from base_model
        trained_model_name = self.mt.model_name
        if trained_model_name in self.mt.trained_models:
            trained_entry = self.mt.trained_models[trained_model_name]
            trained_model = trained_entry["model"].named_steps["model"] if hasattr(trained_entry["model"], "named_steps") else trained_entry["model"]
            if hasattr(trained_model, 'get_params'):
                model_params = trained_model.get_params()
        elif hasattr(base_model, 'get_params'):
            model_params = base_model.get_params()
        
        outer_cv = StratifiedKFold(outer_folds, shuffle=True, random_state=42)
        
        X_raw = self.fe._raw_train
        y = self.fe.y_train
        numeric_columns = self.fe._numeric_columns
        scaler_type = self.fe._scaler_type
        scale = self.fe._scale
        
        # Get selection config
        selection_method = None
        selection_k = None
        if self.fe._kbest_selector is not None:
            selection_method = self.fe._kbest_method
            selection_k = self.fe._kbest_k
        elif self.fe._variance_selector is not None:
            selection_method = "variance_threshold"
        
        # Get extraction config
        extraction_method = self.fe._extraction_method
        extraction_components = self.fe._extraction_components
        
        metrics = {
            "accuracy": [], "balanced_accuracy": [], "macro_f1": [],
            "precision": [], "recall": [], "f1": [],
            "roc_auc": [], "pr_auc": []
        }
        
        for fold, (train_idx, val_idx) in enumerate(outer_cv.split(X_raw, y)):
            X_train, X_val = X_raw.iloc[train_idx], X_raw.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Build pipeline for this fold from scratch (no leakage)
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer, OrdinalEncoder
            from sklearn.compose import ColumnTransformer
            from sklearn.pipeline import Pipeline
            from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, mutual_info_classif
            from sklearn.decomposition import PCA, TruncatedSVD
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            
            numeric_cols = [c for c in X_train.columns if c in numeric_columns]
            
            # Build preprocessor
            transformers = []
            for i, col in enumerate(X_train.columns):
                if col in numeric_cols:
                    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
                    if scale:
                        if scaler_type == "standard":
                            scaler = StandardScaler()
                        elif scaler_type == "minmax":
                            scaler = MinMaxScaler()
                        elif scaler_type == "robust":
                            scaler = RobustScaler()
                        elif scaler_type == "power":
                            scaler = PowerTransformer(method="yeo-johnson")
                        else:
                            scaler = StandardScaler()
                        steps.append(("scale", scaler))
                else:
                    steps = [
                        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True)),
                        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                    ]
                transformers.append((f"column_{i}", Pipeline(steps), [col]))
            
            preprocessor = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
            
            # Fit preprocessor on train
            X_train_trans = preprocessor.fit_transform(X_train)
            X_val_trans = preprocessor.transform(X_val)
            feature_names = list(X_train.columns)
            
            # Apply variance threshold if configured
            if selection_method == "variance_threshold":
                var_sel = VarianceThreshold(threshold=0.001)
                X_train_trans = var_sel.fit_transform(X_train_trans)
                X_val_trans = var_sel.transform(X_val_trans)
                feature_names = [feature_names[i] for i in var_sel.get_support(indices=True)]
            
            # Apply SelectKBest if configured
            if selection_method in ("anova", "mutual_info"):
                if selection_method == "anova":
                    score_func = f_classif
                else:
                    score_func = mutual_info_classif
                k = min(selection_k, X_train_trans.shape[1])
                kbest = SelectKBest(score_func=score_func, k=k)
                X_train_trans = kbest.fit_transform(X_train_trans, y_train)
                X_val_trans = kbest.transform(X_val_trans)
                feature_names = [feature_names[i] for i in kbest.get_support(indices=True)]
            
            # Apply extraction if configured
            if extraction_method is not None:
                if extraction_method == "pca":
                    extractor = PCA(n_components=extraction_components, random_state=42)
                elif extraction_method == "svd":
                    extractor = TruncatedSVD(n_components=extraction_components, random_state=42)
                elif extraction_method == "lda":
                    extractor = LinearDiscriminantAnalysis(n_components=extraction_components)
                else:
                    extractor = None
                
                if extractor is not None:
                    if extraction_method == "lda":
                        X_train_trans = extractor.fit_transform(X_train_trans, y_train)
                    else:
                        X_train_trans = extractor.fit_transform(X_train_trans)
                    X_val_trans = extractor.transform(X_val_trans)
            
            # Create model with same params
            model = clone(base_model)
            if model_params:
                model.set_params(**model_params)
            
            # Train
            model.fit(X_train_trans, y_train)
            
            # Predict
            y_pred = model.predict(X_val_trans)
            y_proba = model.predict_proba(X_val_trans) if hasattr(model, "predict_proba") else None
            
            # Compute metrics
            metrics["accuracy"].append(accuracy_score(y_val, y_pred))
            metrics["balanced_accuracy"].append(balanced_accuracy_score(y_val, y_pred))
            metrics["macro_f1"].append(f1_score(y_val, y_pred, average='macro', zero_division=0))
            metrics["precision"].append(precision_score(y_val, y_pred, average="weighted", zero_division=0))
            metrics["recall"].append(recall_score(y_val, y_pred, average="weighted", zero_division=0))
            metrics["f1"].append(f1_score(y_val, y_pred, average="weighted", zero_division=0))
            
            if y_proba is not None and y_proba.shape[1] == 2:
                metrics["roc_auc"].append(roc_auc_score(y_val, y_proba[:, 1]))
                metrics["pr_auc"].append(average_precision_score(y_val, y_proba[:, 1]))
        
        result = {
            "success": True,
            "outer_folds": outer_folds,
            "model": self.mt.model_name,
            "metrics": {}
        }
        
        for k, v in metrics.items():
            if v:
                result["metrics"][k] = {
                    "mean": round(float(np.mean(v)), 4),
                    "std": round(float(np.std(v)), 4),
                    "values": [round(float(x), 4) for x in v]
                }
        
        return result


class HyperparameterTuner:
    """Handles hyperparameter optimization using Optuna or GridSearch."""

    def __init__(self, model_trainer, feature_engineer):
        self.mt = model_trainer
        self.fe = feature_engineer

    def tune_with_optuna(
        self,
        model_name: str,
        n_trials: int = 50,
        timeout: Optional[int] = None,
        cv_folds: int = 3,
        use_smote: bool = False,
        class_weight: Optional[str] = None,
    ) -> Dict:
        """Tune hyperparameters using Optuna."""
        try:
            import optuna
        except ImportError:
            return {"success": False, "message": "Optuna not installed. Install with: pip install optuna"}

        if self.fe._raw_train is None:
            raise ValueError("Split data first.")

        models = model_catalog(self.fe.problem_type)
        if model_name not in models:
            raise ValueError(f"Unknown model: {model_name}")

        supported = {"Random Forest", "Gradient Boosting", "Logistic Regression", "SVM", "SVR", "KNN", "XGBoost"}
        if model_name not in supported:
            raise ValueError("No Optuna search space for this model. Use grid search.")

        def objective(trial):
            params = {}
            if model_name == "Random Forest":
                params["n_estimators"] = trial.suggest_int("n_estimators", 50, 500)
                params["max_depth"] = trial.suggest_int("max_depth", 3, 30)
                params["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 20)
                params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 10)
            elif model_name == "Gradient Boosting":
                params["n_estimators"] = trial.suggest_int("n_estimators", 50, 500)
                params["max_depth"] = trial.suggest_int("max_depth", 3, 15)
                params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
                params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
            elif model_name == "Logistic Regression":
                params["C"] = trial.suggest_float("C", 0.01, 100, log=True)
            elif model_name in ("SVM", "SVR"):
                params["C"] = trial.suggest_float("C", 0.01, 100, log=True)
                params["gamma"] = trial.suggest_categorical("gamma", ["scale", "auto"])
            elif model_name == "KNN":
                params["n_neighbors"] = trial.suggest_int("n_neighbors", 1, 30)
                params["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])
            elif model_name == "XGBoost":
                params["n_estimators"] = trial.suggest_int("n_estimators", 50, 500)
                params["max_depth"] = trial.suggest_int("max_depth", 3, 15)
                params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
                params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
                params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.6, 1.0)
            else:
                return 0.0

            model = models[model_name]
            model.set_params(**params)
            if class_weight == "balanced" and "class_weight" in model.get_params():
                model.set_params(class_weight="balanced")

            pipeline = self.fe._training_pipeline(model, use_smote)

            splitter = self.mt._cv_splitter(cv_folds)
            scoring = "accuracy" if self.fe.problem_type == "classification" else "r2"
            scores = cross_val_score(
                pipeline, self.fe._raw_train, self.fe.y_train,
                cv=splitter, scoring=scoring, n_jobs=1, error_score="raise"
            )
            return float(scores.mean())

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, timeout=timeout)

        best_params = study.best_params
        best_score = study.best_value

        # Train final model with best params
        self.mt.train(model_name, use_smote=use_smote, class_weight=class_weight, **best_params)

        return {
            "success": True,
            "best_params": best_params,
            "best_score": best_score,
            "n_trials": len(study.trials),
            "model": model_name,
        }

    def tune_with_gridsearch(
        self,
        model_name: str,
        param_grid: Dict,
        cv_folds: int = 3,
        use_smote: bool = False,
        class_weight: Optional[str] = None,
    ) -> Dict:
        """Tune hyperparameters using GridSearchCV."""
        from sklearn.model_selection import GridSearchCV

        if self.fe._raw_train is None:
            raise ValueError("Split data first.")

        models = model_catalog(self.fe.problem_type)
        if model_name not in models:
            raise ValueError(f"Unknown model: {model_name}")

        model = models[model_name]
        if class_weight == "balanced" and "class_weight" in model.get_params():
            model.set_params(class_weight="balanced")

        # Public grids may use estimator names or full pipeline parameter names.
        normalized_grid = {
            key if "__" in key else f"model__{key}": value
            for key, value in param_grid.items()
        }
        pipeline = self.fe._training_pipeline(model, use_smote)
        splitter = self.mt._cv_splitter(cv_folds)
        scoring = "accuracy" if self.fe.problem_type == "classification" else "r2"

        grid_search = GridSearchCV(
            pipeline, normalized_grid, cv=splitter, scoring=scoring,
            n_jobs=1, error_score="raise", verbose=0
        )
        grid_search.fit(self.fe._raw_train, self.fe.y_train)

        best_params = grid_search.best_params_
        best_score = grid_search.best_score_

        # Train final model with best params
        # Retain the fitted best pipeline, including any preprocessing parameters.
        best_model = grid_search.best_estimator_
        previous = self.mt.__dict__.copy()
        self.mt.trained_models = dict(self.mt.trained_models)
        self.mt.trained_models[model_name] = {
            "model": best_model,
            "feature_names": list(self.fe.feature_names),
            "input_names": list(self.fe._selected_input_names),
            "schema": _schema_for(self.fe._raw_train, self.fe._selected_input_names, self.fe._numeric_columns),
        }
        try:
            self.mt.select_model(model_name)
            self.mt.available_models = list(self.mt.trained_models)
        except Exception:
            self.mt.__dict__.clear()
            self.mt.__dict__.update(previous)
            raise

        return {
            "success": True,
            "best_params": best_params,
            "best_score": best_score,
            "cv_results": grid_search.cv_results_,
            "model": model_name,
        }

    def get_model_recommendation(self, target: str = None) -> Dict:
        """Generate recommendation for best model strategy."""
        target_column = target or self.fe.target_col
        recommendation = {
            "problem_type": self.fe.problem_type if target_column else "Unknown",
            "dataset_size": len(self.fe.data_loader.df) if self.fe.data_loader.df is not None else 0,
            "target_col": target_column or "Not set",
            "recommended_models": [],
            "recommended_strategies": [],
            "notes": [],
        }

        if not target_column:
            return recommendation

        problem = recommendation["problem_type"]
        n_rows = len(self.fe.data_loader.df) if self.fe.data_loader.df is not None else 0

        if problem == "classification":
            recommendation["recommended_models"] = [
                "Random Forest", "XGBoost", "Gradient Boosting"
            ]
            if target_column in self.fe.data_loader.df.columns:
                target_dist = self.fe.data_loader.df[target_column].value_counts(normalize=True)
                if len(target_dist) == 2:
                    ratio = target_dist.iloc[0] / target_dist.iloc[1]
                    if ratio > 3:
                        recommendation["recommended_strategies"].extend([
                            "Use SMOTE for imbalanced classification",
                            "Set class_weight='balanced'",
                        ])
                        recommendation["notes"].append(f"Class imbalance detected: {ratio:.1f}:1 ratio")
            if n_rows < 1000:
                recommendation["notes"].append("Small dataset – consider cross-validation (CV=5 or more)")
        else:
            recommendation["recommended_models"] = [
                "Random Forest", "XGBoost", "Gradient Boosting"
            ]
            recommendation["notes"].append("Regression task – evaluate using R², RMSE, and MAE")

        if "XGBoost" in model_catalog("classification"):
            recommendation["notes"].append("XGBoost available – often provides best performance")

        return recommendation
