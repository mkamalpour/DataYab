# DataYab

**[Explore the interactive project presentation](docs/overview.html)** — open locally in your browser; works offline.

Open a table, find data-quality problems, and compare prediction models without writing a notebook. DataYab runs locally as a **Streamlit web app** or **Tkinter desktop app**, or from the command line.

## Try it first

Open a CSV or Excel table and inspect the column types and missing values before training. Choose the target column and task, then compare held-out scores. Keep an untouched copy of your input and export results to a separate file.

<details>
<summary>Using the existing managed Windows workspace</summary>

Assigned environment: **base**. From this repository folder in PowerShell:

```powershell
& 'G:\AnaConda\install\python.exe' app.py --streamlit
```

The launcher uses your active Python interpreter. Activate a compatible
environment with the listed dependencies before launching.

</details>

## Quick start

Use **Python 3.13** (tested with 3.13.5) from an existing compatible environment. Requirements pin the versions validated together. Standard Windows Python includes Tkinter; Linux may require `python3-tk`.

### Streamlit Web UI (recommended)
```powershell
conda activate base  # Or use your existing compatible environment.
# Install dependencies if they are not already available in your environment.
python -m pip install -r requirements.txt
python -m pip install -r requirements-streamlit.txt
python app.py --streamlit
```

### Tkinter Desktop App
```powershell
python app.py --tkinter
# or just
python app.py
```

### CLI Mode
```powershell
python app.py --cli --file "path/to/dataset.csv"
python app.py --cli --file "path/to/dataset.csv" --target outcome --task classification
python app.py --cli --file "path/to/dataset.arff" --target Result --task classification
python tools/profile_data.py "path/to/dataset.csv" --output "path/to/profile.json"

# Write a deduplicated copy plus a Markdown quality report (source is untouched).
python tools/clean_dataset.py "path/to/Training Dataset.arff" --target Result --csv
```

## Workflow

1. Load CSV, Excel, JSON records, Parquet, `.arr` array files (NumPy arrays, Arrow/Feather tables, or delimited text), or Weka `.arff` datasets. Tables support up to 1,000,000 rows and 2,000 columns; flatten nested arrays/objects first.
2. Inspect the dataset quality report (duplicates, missing values, constant columns, class balance, strongest correlations). Automatic cleaning reports duplicates and converts numeric text but keeps every row; removing duplicates or outliers is an explicit action. The cleaned working table can be exported as CSV or ARFF.
3. Choose a target and train/test split. The UI and CLI support an explicit classification/regression override; automatic detection uses a low-cardinality integer heuristic.
4. **Feature selection** (choose which original columns feed the model) and **feature extraction** (build components from them) are separate stages. Selection offers Random Forest importance, mutual information, ANOVA F-test, correlation with the target, recursive feature elimination, a constant-column filter, and a manual column list. Extraction offers PCA, Truncated SVD, and LDA (classification only). Selection resets extraction; extraction leaves the selected columns intact. Data and feature changes clear outdated models.
5. Evaluate holdout metrics and charts, then predict from raw inputs. Desktop mode also supports batch CSV prediction and model import/export.

## Reproducible experiments (Streamlit)

Streamlit has five workspaces. **Data** covers upload, exploration, cleaning, insights, and validation. **Experiments** runs repeatable classification and regression studies. **Modeling** provides hands-on feature engineering, training, and evaluation. Use **Predict** for models trained or imported there. **Advanced analytics** covers time series, clustering, and anomaly detection.

Open **Experiments** and use the current Data working table, upload one CSV, or upload several CSVs with matching columns. Confirm file order, select a target, and exclude columns unavailable at prediction time. Choose one or more models. The leaderboard uses identical validation splits and ranks by mean balanced accuracy for classification or mean RMSE for regression. The winner alone is evaluated on the reserved holdout.

- **Random holdout** reserves 20% of labeled rows. Classification uses stratified splits. Optional feature-count tuning uses inner cross-validation on training rows only.
- **Final file holdout** reserves the last file in the displayed order. Arrange periodic files oldest to newest. Each validation fold fits on earlier files and scores the next file. With five yearly files, choose up to three folds. For regression, nested search uses expanding windows inside the training partition. Keep rows in chronological order within each file.
- **Heart failure recipe** derives features from a compatible raw table. Quantiles and scaling statistics are fitted on training rows at each split. Leave the recipe off for already-derived columns.
- Optional binary threshold tuning uses validation-fold probabilities. The cutoff and positive class appear in the report.
- Grid and random searches are built in. Bayesian search is available when Optuna is installed.
- Review fold scores, holdout metrics, residuals, and permutation importance. Regression explanations also include partial dependence, individual prediction curves, a surrogate tree with fidelity, and optional sampled local Shapley contributions.
- Download a single report ZIP with settings and results, or export holdout predictions as CSV. Score a new CSV with the fitted winner from the same experiment.

For multi-output tables, run each target separately and exclude companion outcomes that will be unavailable at prediction time.

See the [project memory](docs/PROJECT_MEMORY.md) for the environment and general workflow decisions.

## Advanced Analytics (Streamlit)

The Streamlit UI includes dedicated tabs for:
- **Time Series**: Decomposition, ARIMA forecasting, stationarity testing (ADF)
- **Clustering**: K-Means, DBSCAN, Hierarchical, and Gaussian Mixture Models. Select numeric features and standard, Min–Max, or robust scaling. Compare all four methods with the same scaling, inspect silhouette, Davies–Bouldin, Calinski–Harabasz, and noise counts, and export the comparison or assignments as CSV. For DBSCAN, quality metrics describe assigned rows and exclude noise. Silhouette uses at most 2,000 rows.
- **Anomaly Detection**: Isolation Forest, Local Outlier Factor, One-Class SVM, Z-Score, IQR

## Modeling details

Missing target rows are excluded. Imputation, scaling, categorical encoding, PCA, and sampling are fitted inside each training pipeline and cross-validation fold. Unknown categories are supported through ordinal encoding; assess whether its imposed ordering suits your data.

Comparison ranks training cross-validation scores, separate from reserved holdout evaluation. Repeated exploration can still overfit choices: validate final decisions on fresh data. CV following manual feature exploration is conditional on those choices. SMOTE supports numeric inputs; use supported class weights for mixed categorical datasets. XGBoost is optional and outside the tested base installation.

Exported packages contain preprocessing and raw-input schemas, enabling prediction without the original dataset. Imports require matching dependency versions; retrain old incomplete packages. Only open trusted model files: joblib/pickle can execute code.

## Local workspace and data

The application is intended for one local user. Large datasets and model comparisons may take time and memory.

Existing datasets and reports remain local, excluded from Git alongside model packages, environments, and caches. Files previously published remain in older Git history.

## Structure

- `app.py`: launcher and CLI
- `backend/`: modular exploration, cleaning, and model pipelines
  - `backend/core.py`: unified interface using modular components
  - `backend/modules/`: 11 focused modules (data_loader, data_cleaner, feature_engineering, modeling, prediction, visualization, insights, pipeline, validation, advanced_analytics)
- `frontend/desktop.py`: Tkinter desktop application
- `frontend/streamlit/`: Streamlit web application
- `tools/profile_data.py`: detailed JSON dataset profiler
- `tools/clean_dataset.py`: deduplicated ARFF/CSV copy plus Markdown quality report
- `tests/`: synthetic-data regression tests

## Validation

Diagnostics are written to `logs/datayab.log` with timestamps, operation durations
and exception tracebacks. Logs rotate at 2 MB with three backups. Streamlit's
sidebar offers **Diagnostics / logs** to view or download the latest entries.
Set `DATAYAB_LOG_DIR` to use another location; if it is unwritable, diagnostics
fall back to the console. Logs are excluded from Git. Review logs before sharing:
exception messages can include file paths or column names.

```powershell
# Install dependencies if they are not already available in your environment.
python -m pip install pytest==9.1.1 httpx==0.28.1
python -m pytest tests -q
python -m pip check
```

Regression tests cover training-only preprocessing, model export/import, regression, stacking, state invalidation, uploads, request guards, report escaping, ARFF/ARR loading, selection and extraction methods, dataset quality reporting, and ARFF/CSV export.

Run the regression suite in your active environment to verify your installation.

Prediction probabilities are uncalibrated model outputs, not guarantees of correctness. The evaluation model selector has an explicit accessible label.

No license file is included.

Core cleaned-data, batch-prediction, model and HTML-report exports are staged before replacing the destination. Failed writes preserve the previous export; locked destinations return an error rather than a false success.

Failed model selection and cleaning restore the previous working state. Nested array cells are rejected before replacing a dataset, and summaries tolerate entirely missing columns.

See the [engineering audit](docs/ENGINEERING_AUDIT.md) for the dated test baseline, project assessment, environment assignment and remaining work.

## Additional workflow improvements

Classification metrics now include balanced accuracy, macro F1 and the training-majority baseline; regression includes a training-mean baseline and RMSE skill.

Train a model and inspect Metrics in the web/desktop interface or CLI. Positive regression RMSE skill beats the baseline.
