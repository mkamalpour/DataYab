# DataYab project memory

DataYab is a general-purpose workbench for tabular classification and regression. Keep research datasets, papers, and study outputs in their reference directories. The repository contains application code, general documentation, and synthetic tests.

## Environment

The workspace registry and VS Code assign DataYab to Anaconda `base` at `G:\AnaConda\install`. Verification used Python 3.13.5. The dependency check reported no broken requirements. XGBoost, LightGBM, CatBoost, and Optuna are available in the managed environment.

From the DataYab repository:

```powershell
& 'G:\AnaConda\install\python.exe' app.py --streamlit
```

## Workbench

- **Data** covers upload, exploration, quality checks, and preparation.
- **Experiments** accepts the working table or matching CSV files. Pick a task, target, predictors, models, and split. Compare on shared validation folds. The winner is evaluated on the reserved holdout.
- **Modeling** provides manual feature selection and extraction, training, stacking, evaluation, and model export.
- **Predict** scores new rows using a fitted or imported workbench model. Experiments also scores a new CSV with its fitted winner.
- **Advanced analytics** provides time series, clustering, and anomaly detection.

Random experiments support nested feature-count and hyperparameter search. Chronological regression also supports nested search when each file and its rows are time-ordered. Binary thresholds can be learned from validation predictions. Regression offers residual analysis, permutation importance, dependence plots, individual curves, surrogate trees, and sampled local Shapley explanations. The downloadable experiment ZIP contains configuration, scores, explanations, and predictions.

The app automates an F-test feature-count search. Other selectors and extraction methods are available in Modeling. Automated multi-strategy feature ablation and LIME remain outside the experiment workflow.
