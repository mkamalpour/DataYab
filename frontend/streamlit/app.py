"""
DataYab Streamlit Frontend
A modern, memory-efficient UI for the DataYab ML workbench.
Run with: streamlit run frontend/streamlit/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import io
import base64
from pathlib import Path
import sys
import hashlib
import tempfile
from contextlib import contextmanager
from zipfile import ZIP_DEFLATED, ZipFile

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.core import DataYabCore
from backend.logging_utils import get_logger, log_path, recent_log


# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="DataYab | ML Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': "DataYab - Local ML Workbench for Tabular Data"
    }
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e293b 0%, #334155 100%);
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
    }
    .metric-card {
        background: #f8fafc;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #10b981;
        margin: 0.5rem 0;
    }
    .warning-card {
        background: #fef3c7;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #f59e0b;
        margin: 0.5rem 0;
    }
    .error-card {
        background: #fee2e2;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ef4444;
        margin: 0.5rem 0;
    }
    .success-card {
        background: #d1fae5;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #10b981;
        margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 24px;
        background: #f1f5f9;
        border-radius: 8px 8px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background: #10b981 !important;
        color: white !important;
    }
    div[data-testid="stExpander"] details {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
    }
    .stButton > button {
        width: 100%;
        border-radius: 6px;
        font-weight: 500;
    }
    .stDownloadButton > button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


# ==================== SESSION STATE ====================
if 'core' not in st.session_state:
    st.session_state.core = DataYabCore()
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'split_done' not in st.session_state:
    st.session_state.split_done = False


# ==================== HELPER FUNCTIONS ====================
def get_core() -> DataYabCore:
    return st.session_state.core


def show_status(message: str, type: str = "info"):
    """Show status message in sidebar."""
    if type == "success":
        st.sidebar.success(message)
    elif type == "warning":
        st.sidebar.warning(message)
    elif type == "error":
        st.sidebar.error(message)
    else:
        st.sidebar.info(message)


def plotly_histogram(df: pd.DataFrame, column: str, bins: int = 30):
    """Create plotly histogram."""
    fig = px.histogram(df, x=column, nbins=bins, title=f"Distribution of {column}")
    fig.update_layout(template="plotly_white", height=400)
    return fig


def plotly_boxplot(df: pd.DataFrame, column: str):
    """Create plotly boxplot."""
    fig = px.box(df, y=column, title=f"Box Plot — {column}")
    fig.update_layout(template="plotly_white", height=400)
    return fig


def plotly_correlation_heatmap(df: pd.DataFrame, max_cols: int = 20):
    """Create plotly correlation heatmap."""
    num = df.select_dtypes(include=np.number)
    if num.empty:
        return go.Figure().update_layout(title="No numeric columns available")
    if num.shape[1] > max_cols:
        num = num.iloc[:, :max_cols]
    corr = num.corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu",
        zmin=-1, zmax=1,
        title="Correlation Matrix"
    )
    fig.update_layout(template="plotly_white", height=max(500, len(corr) * 25))
    return fig


def plotly_missing_heatmap(df: pd.DataFrame):
    """Create plotly missing values heatmap."""
    fig = px.imshow(
        df.isnull().astype(int),
        aspect="auto",
        color_continuous_scale="Viridis",
        title="Missing Values Map"
    )
    fig.update_layout(template="plotly_white", height=500)
    return fig


def plotly_target_distribution(df: pd.DataFrame, target: str):
    """Create plotly target distribution."""
    if df[target].nunique() <= 20:
        vc = df[target].value_counts().reset_index()
        vc.columns = [target, 'count']
        fig = px.bar(vc, x=target, y='count', title=f"Target Distribution — {target}", text='count')
        fig.update_traces(textposition='outside')
    else:
        fig = px.histogram(df, x=target, nbins=40, title=f"Target Distribution — {target}")
    fig.update_layout(template="plotly_white", height=400)
    return fig


def plotly_scatter(df: pd.DataFrame, x_col: str, y_col: str, hue_col: str = None):
    """Create plotly scatter plot."""
    if hue_col and hue_col in df.columns:
        fig = px.scatter(df, x=x_col, y=y_col, color=hue_col, title=f"{x_col} vs {y_col}")
    else:
        fig = px.scatter(df, x=x_col, y=y_col, title=f"{x_col} vs {y_col}")
    fig.update_layout(template="plotly_white", height=500)
    return fig


def plotly_confusion_matrix(cm: list, labels: list):
    """Create plotly confusion matrix."""
    fig = px.imshow(
        cm,
        text_auto=True,
        x=labels,
        y=labels,
        color_continuous_scale="Blues",
        title="Confusion Matrix"
    )
    fig.update_layout(template="plotly_white", height=400)
    fig.update_xaxes(title="Predicted")
    fig.update_yaxes(title="Actual")
    return fig


def plotly_roc_curve(fpr: np.ndarray, tpr: np.ndarray):
    """Create plotly ROC curve."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC'))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random', line=dict(dash='dash')))
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template="plotly_white",
        height=400
    )
    return fig


def plotly_precision_recall(precision: np.ndarray, recall: np.ndarray):
    """Create plotly precision-recall curve."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recall, y=precision, mode='lines', name='PR'))
    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template="plotly_white",
        height=400
    )
    return fig


def plotly_residuals(y_pred: np.ndarray, y_test: np.ndarray):
    """Create plotly residuals plot."""
    fig = px.scatter(x=y_pred, y=y_test - y_pred, title="Residuals Plot", labels={'x': 'Prediction', 'y': 'Residual'})
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(template="plotly_white", height=400)
    return fig


def plotly_feature_importance(importance: dict):
    """Create plotly feature importance."""
    if not importance:
        return None
    fi = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    top = dict(list(fi.items())[:20])
    fig = px.bar(
        x=list(top.values())[::-1],
        y=list(top.keys())[::-1],
        orientation='h',
        title="Feature Importance",
        labels={'x': 'Importance Score', 'y': 'Feature'}
    )
    fig.update_layout(template="plotly_white", height=max(400, len(top) * 25))
    return fig


def plotly_learning_curve(train_sizes, train_scores, test_scores):
    """Create plotly learning curve."""
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=train_sizes, y=train_mean, mode='lines+markers', name='Training',
        line=dict(color='blue'), error_y=dict(type='data', array=train_std)
    ))
    fig.add_trace(go.Scatter(
        x=train_sizes, y=test_mean, mode='lines+markers', name='Validation',
        line=dict(color='red'), error_y=dict(type='data', array=test_std)
    ))
    fig.update_layout(
        title="Learning Curve",
        xaxis_title="Training Examples",
        yaxis_title="Score",
        template="plotly_white",
        height=400
    )
    return fig


def df_to_csv_download(df: pd.DataFrame, filename: str):
    """Create CSV download button."""
    csv = df.to_csv(index=False)
    st.download_button(
        label=f"📥 Download {filename}",
        data=csv,
        file_name=filename,
        mime="text/csv"
    )


@contextmanager
def temporary_file(data, suffix):
    with tempfile.TemporaryDirectory(prefix="datayab-") as directory:
        path = Path(directory) / ("input" + suffix)
        path.write_bytes(data)
        yield str(path)


def format_metric(value):
    try:
        return f"{float(value):.4f}" if value is not None and np.isfinite(float(value)) else "N/A"
    except (TypeError, ValueError):
        return "N/A"


def report_error(message):
    logger = get_logger()
    if sys.exc_info()[0] is not None:
        logger.exception("UI operation failed")
    else:
        logger.warning("UI operation rejected: %s", message)
    st.error(str(message))


@contextmanager
def guarded_tab(tab):
    with tab:
        try:
            yield
        except Exception as error:
            report_error(f"Could not complete this action: {error}")
            st.caption("Details were recorded in Diagnostics. Other tabs remain available.")


def prepare_export(core, kind, key):
    extension = '.joblib' if kind == 'pipeline' else '.html'
    if st.button('Prepare ' + kind, key=key):
        try:
            with tempfile.TemporaryDirectory(prefix='datayab-export-') as directory:
                path = Path(directory) / ('datayab' + extension)
                result = (core.save_pipeline if kind == 'pipeline' else core.export_report)(str(path))
                if result.get('success'):
                    st.session_state[key + '_data'] = path.read_bytes()
                else:
                    report_error(result.get('message', 'Export failed'))
        except Exception as error:
            report_error(str(error))
    if key + '_data' in st.session_state:
        st.download_button('Download ' + kind, st.session_state[key + '_data'],
                           'datayab' + extension, key=key + '_download')


# ==================== MAIN APP ====================
def render_experiment(core):
    from backend.modules.experiment import (
        combine_csv_files, experiment_models, experiment_search_methods, predict_experiment, run_experiment,
    )

    st.header("Experiments")
    st.write("Fit a classification or regression model and evaluate it on reserved rows.")
    use_working_table = core.df is not None and st.checkbox(
        "Use the working table from Data", key="experiment_working_table"
    )
    uploads = [] if use_working_table else st.file_uploader(
        "Upload one or more CSV files",
        type=["csv"],
        accept_multiple_files=True,
        key="experiment_uploads",
        help="Files must contain the same columns. To test on the newest file, place it last.",
    )
    if not uploads and not use_working_table:
        for key in ("experiment_input", "experiment_output"):
            st.session_state.pop(key, None)
        st.info("Upload a CSV to get started. Use multiple files for a final-file holdout.")
        return

    if use_working_table:
        digest = hashlib.sha256(pd.util.hash_pandas_object(core.df).to_numpy().tobytes()).hexdigest()
        token = ("working table", digest, tuple(core.df.columns), tuple(map(str, core.df.dtypes)))
        files = [("Working table", b"")]
    else:
        if len(uploads) > 1 and st.checkbox("Order files by filename", key="experiment_sort_files", value=True):
            uploads = sorted(uploads, key=lambda file: file.name.casefold())
        files = [(upload.name, upload.getvalue()) for upload in uploads]
        token = tuple((name, hashlib.sha256(content).hexdigest()) for name, content in files)
    cached = st.session_state.get("experiment_input")
    if cached is None or cached[0] != token:
        st.session_state.pop("experiment_output", None)
        try:
            if use_working_table:
                frame = core.df.copy()
                groups = pd.Series("Working table", index=range(len(frame)))
            else:
                frame, groups = combine_csv_files(uploads)
        except (ValueError, TypeError) as error:
            st.error(str(error))
            return
        st.session_state.experiment_input = (token, frame, groups)
    else:
        _, frame, groups = cached

    st.caption(f"{len(frame):,} rows · {len(frame.columns):,} columns · {len(files):,} files")
    with st.expander("File order and data preview"):
        st.dataframe(
            pd.DataFrame({"Order": range(1, len(files) + 1), "File": [name for name, _ in files]}),
            hide_index=True,
            use_container_width=True,
        )
        st.dataframe(frame.head(20), hide_index=True, use_container_width=True)

    target_column, task_column, model_column = st.columns(3)
    target = target_column.selectbox("Target", frame.columns, index=len(frame.columns) - 1, key="experiment_target")
    task = task_column.selectbox("Task", ["classification", "regression"], format_func=str.title, key="experiment_task")
    models = model_column.multiselect(
        "Models to compare", experiment_models(task), default=["Linear"],
        key=f"experiment_models_{task}",
        help="Models use the same validation folds. The highest-ranked model is evaluated on the holdout.",
    )
    split_column, folds_column = st.columns([2, 1])
    strategies = ["random", "final_file"] if len(files) >= 4 else ["random"]
    split_labels = {"random": "Random holdout", "final_file": "Final file holdout"}
    holdout = split_column.selectbox(
        "Holdout strategy",
        strategies,
        format_func=split_labels.__getitem__,
        key="experiment_holdout",
    )
    max_folds = min(10, len(files) - 2) if holdout == "final_file" else 10
    folds = folds_column.number_input(
        "CV folds", min_value=2, max_value=max_folds, value=min(5, max_folds), step=1,
        key=f"experiment_folds_{holdout}_{max_folds}",
    )
    if holdout == "final_file":
        st.caption(f"Reserved file · {files[-1][0]}")
    else:
        st.caption("Random holdout reserves a subset of rows from the uploaded data.")
        if len(files) < 4:
            st.caption("Final-file holdout requires at least four files in chronological order.")

    recipe = None
    if task == "classification":
        recipe = st.selectbox(
            "Feature recipe", [None, "heart_failure"], key="experiment_recipe",
            format_func=lambda value: "Heart failure (raw columns)" if value else "None",
            help="Apply domain-specific features from the raw heart failure study predictors.",
        )

    excluded = st.multiselect(
        "Exclude predictors",
        [column for column in frame.columns if column != target],
        key="experiment_excluded",
        help="Exclude any columns unavailable at prediction time, including other measured outcomes.",
    )
    tune_features = False
    search = None
    if holdout == "random" or task == "regression":
        with st.expander("Tuning options"):
            tune_features = st.checkbox(
                "Tune feature count", key="experiment_tune_features",
                help="Choose how many features to keep using an inner cross-validation search.",
            )
            methods = experiment_search_methods()
            search = st.selectbox(
                "Hyperparameter search", list(methods), key="experiment_search",
                format_func=methods.__getitem__,
                help="Search model-specific settings within each training fold. Grid search can take longer.",
            )
            if holdout == "final_file":
                st.caption("Tuning uses expanding windows within the training rows. Keep rows ordered by time inside each file.")
    explain = st.checkbox("Explain holdout predictions", value=True, key="experiment_explain")
    local_explanations = explain and task == "regression" and len(frame.columns) - len(excluded) <= 33 and st.checkbox(
        "Estimate local Shapley contributions", key="experiment_shapley",
        help="Explain up to 12 holdout predictions by sampling feature orders and training reference rows.",
    )
    tune_threshold = task == "classification" and frame[target].nunique() == 2 and st.checkbox(
        "Tune the binary decision threshold", key="experiment_threshold",
        help="Choose a cutoff for the second class using predictions from the validation folds."
    )
    settings = (token, target, task, tuple(models), holdout, folds, recipe, tuple(excluded),
                tune_features, explain, search, tune_threshold, local_explanations)
    if st.button("Run experiment", type="primary", key="experiment_run", disabled=not models):
        st.session_state.pop("experiment_output", None)
        with st.spinner("Fitting the model and evaluating folds…"):
            try:
                result = run_experiment(
                    frame.drop(columns=excluded), groups, target=target, task=task, model=models,
                    holdout=holdout, folds=folds, recipe=recipe, tune_features=tune_features,
                    explain=explain, search=search, tune_threshold=tune_threshold,
                    local_explanations=local_explanations,
                )
            except (ValueError, TypeError) as error:
                st.error(str(error))
                return
        st.session_state.experiment_output = (settings, result)

    output = st.session_state.get("experiment_output")
    if output is None or output[0] != settings:
        return
    result = output[1]
    st.subheader("Model comparison")
    st.dataframe(result["leaderboard"], hide_index=True, use_container_width=True)
    st.subheader(f"Holdout results · {result['winner']}")
    if result["threshold"] is not None:
        st.caption(f"Cutoff for class {result['positive_class']} · {result['threshold']:.2f}")
    if result["best_parameters"]:
        with st.expander("Chosen parameters"):
            st.json(result["best_parameters"])
    summary = pd.DataFrame(
        [(name, format_metric(value) if isinstance(value, float) else str(value))
         for name, value in result["summary"].items()],
        columns=["Measure", "Value"],
    )
    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True,
    )
    st.subheader("Cross-validation folds")
    fold_results = result["folds"]
    if "Selected features" in fold_results:
        fold_results = fold_results.astype({"Selected features": "string"})
    st.dataframe(fold_results, hide_index=True, use_container_width=True)
    feature_search = result.get("feature_search")
    if feature_search is not None and not feature_search.empty:
        st.subheader("Feature-count search")
        st.dataframe(
            feature_search.astype({"Selected features": "string"}),
            hide_index=True,
            use_container_width=True,
        )
    if search and not result["parameter_search"].empty:
        with st.expander("Hyperparameter search results"):
            table = result["parameter_search"]
            if "selectkbest__k" in table:
                table = table.astype({"selectkbest__k": "string"})
            st.dataframe(table, hide_index=True, use_container_width=True)
    if not result["feature_ranks"].empty:
        st.subheader("Final model feature ranks")
        st.dataframe(result["feature_ranks"], hide_index=True, use_container_width=True)
    if not result["permutation"].empty:
        st.subheader("Permutation feature importance")
        st.caption("Measures how shuffling one predictor changes balanced accuracy or increases RMSE.")
        st.dataframe(result["permutation"], hide_index=True, use_container_width=True)
    if not result["dependence"].empty:
        with st.expander("Partial dependence and individual prediction curves"):
            dependence = result["dependence"]
            feature = st.selectbox("Predictor to explore", dependence["Predictor"].unique(),
                                   key="experiment_dependence")
            profiles = dependence.loc[dependence["Predictor"] == feature]
            traces = result["individual_effects"]
            figure = go.Figure()
            for _, trace in traces.loc[traces["Predictor"] == feature].groupby("Combined row"):
                figure.add_scatter(x=trace["Value"], y=trace["Prediction"], mode="lines",
                                   line={"color": "rgba(130,130,150,0.25)"}, showlegend=False)
            figure.add_scatter(x=profiles["Value"], y=profiles["Mean prediction"], mode="lines",
                               name="Mean prediction", line={"width": 4})
            figure.update_layout(xaxis_title=feature, yaxis_title="Predicted outcome")
            st.plotly_chart(figure, use_container_width=True, key="experiment_dependence_chart")
    if result["surrogate"] is not None:
        with st.expander("Surrogate decision tree"):
            surrogate = result["surrogate"]
            st.metric("Holdout R² against the fitted model", format_metric(surrogate["R² against model predictions"]))
            st.code(surrogate["Rules"], language=None)
    if not result["shapley"].empty:
        with st.expander("Local Shapley contributions"):
            attribution = result["shapley"]
            row = st.selectbox("Combined dataset row", attribution["Combined row"].unique(), key="experiment_shapley_row")
            contribution = attribution.loc[attribution["Combined row"] == row]
            st.caption(f"Baseline {contribution['Baseline'].iloc[0]:.4g} · prediction {contribution['Prediction'].iloc[0]:.4g}")
            figure = px.bar(contribution.sort_values("Contribution"), x="Contribution", y="Predictor", orientation="h")
            st.plotly_chart(figure, use_container_width=True, key="experiment_shapley_chart")
    st.subheader("Holdout predictions")
    predictions = result["predictions"]
    if task == "classification":
        actual = predictions["Actual"].astype(str)
        predicted = predictions["Predicted"].astype(str)
        labels = sorted(set(actual) | set(predicted))
        if len(labels) <= 25:
            matrix = pd.crosstab(actual, predicted).reindex(index=labels, columns=labels, fill_value=0)
            figure = plotly_confusion_matrix(matrix.to_numpy(), labels)
            st.plotly_chart(figure, use_container_width=True, key="experiment_confusion")
    else:
        sample = predictions.sample(2500, random_state=42) if len(predictions) > 2500 else predictions
        figure = plotly_scatter(sample, "Actual", "Predicted")
        bounds = sample[["Actual", "Predicted"]]
        low, high = bounds.min().min(), bounds.max().max()
        figure.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line={"dash": "dash", "color": "gray"})
        figure.update_layout(height=400)
        st.plotly_chart(figure, use_container_width=True, key="experiment_scatter")
        residuals = plotly_scatter(sample, "Predicted", "Residual")
        residuals.add_hline(y=0, line_dash="dash")
        st.plotly_chart(residuals, use_container_width=True, key="experiment_residual")
        if len(sample) < len(predictions):
            st.caption(f"Chart shows {len(sample):,} sampled holdout rows.")
    st.dataframe(predictions, hide_index=True, use_container_width=True)
    st.download_button(
        "Download holdout predictions",
        predictions.to_csv(index=False).encode("utf-8"),
        file_name="experiment_predictions.csv",
        mime="text/csv",
        key="experiment_download",
    )
    archive = io.BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as report:
        report.writestr("settings.json", json.dumps({
            "files": [name for name, _ in files], "target": target, "task": task,
            "models": models, "winner": result["winner"], "holdout": holdout,
            "folds": folds, "recipe": recipe, "excluded_predictors": excluded,
            "tune_features": tune_features, "search": search, "explain": explain,
            "local_explanations": local_explanations,
            "threshold": result["threshold"], "positive_class": result["positive_class"],
            "best_parameters": result["best_parameters"],
        }, default=str, indent=2))
        report.writestr("holdout_metrics.csv", pd.Series(result["summary"], name="Value").to_csv())
        for table in ("leaderboard", "folds", "feature_search", "parameter_search", "feature_ranks", "permutation",
                      "dependence", "individual_effects", "shapley", "predictions"):
            if not result[table].empty:
                report.writestr(f"{table}.csv", result[table].to_csv(index=False))
        if result["surrogate"] is not None:
            surrogate = result["surrogate"]
            report.writestr("surrogate.txt", f"Holdout R²: {surrogate['R² against model predictions']}\n\n{surrogate['Rules']}")
    st.download_button("Download experiment report", archive.getvalue(), "datayab_experiment.zip",
                       mime="application/zip", key="experiment_report")
    with st.expander(f"Predict new rows with {result['winner']}"):
        st.caption("Required predictors · " + ", ".join(map(str, result["artifact"][1])))
        batch = st.file_uploader("Upload a prediction CSV", type=["csv"], key="experiment_batch_upload")
        if batch is not None:
            batch_token = hashlib.sha256(batch.getvalue()).hexdigest()
            if st.button("Predict CSV", key="experiment_batch_predict"):
                st.session_state.pop("experiment_batch_result", None)
                try:
                    batch_frame, _ = combine_csv_files([batch])
                    scored = predict_experiment(result["artifact"], batch_frame)
                    st.session_state.experiment_batch_result = (settings, batch_token, scored)
                except (ValueError, TypeError) as error:
                    st.error(str(error))
            saved = st.session_state.get("experiment_batch_result")
            if saved is not None and saved[:2] == (settings, batch_token):
                scored = saved[2]
                st.dataframe(scored, hide_index=True, use_container_width=True)
                st.download_button("Download batch predictions", scored.to_csv(index=False),
                                   "datayab_batch_predictions.csv", "text/csv", key="experiment_batch_download")


def main():
    core = get_core()
    st.session_state.data_loaded = core.df is not None
    st.session_state.split_done = core.feature_engineer._raw_train is not None
    st.session_state.model_trained = core.model is not None

    current_table = (id(core.df), getattr(core, "_data_revision", 0), id(core.model))
    if st.session_state.get('_analysis_table') != current_table:
        for key in list(st.session_state):
            if key.endswith('_data') or key in ('ts_result', 'cluster_result', 'cluster_comparison', 'anomaly_result'):
                del st.session_state[key]
        st.session_state._analysis_table = current_table

    # Header
    st.markdown("""
    <div class="main-header">
        <h1 style="margin: 0;">📊 DataYab</h1>
        <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">Local ML Workbench for Tabular Data — Explore, Clean, Train, Predict</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar - Status
    with st.sidebar:
        with st.expander("Diagnostics / logs"):
            st.caption(str(log_path()))
            tail = recent_log()
            st.download_button("Download recent log", tail, "datayab-diagnostics.log", "text/plain", key="diagnostic_log")
            if st.checkbox("Show recent log"):
                st.code(tail[-12000:], language="text")
        st.header("📋 Status")
        if core.data_loader.df is not None:
            info = core.get_info()
            st.metric("Rows", f"{info['rows']:,}")
            st.metric("Columns", info['cols'])
            st.metric("Memory", f"{info['memory_mb']} MB")
            if core.target_col:
                st.metric("Target", core.target_col)
            if core.problem_type:
                st.metric("Problem Type", core.problem_type.upper())
            if core.model_name:
                st.metric("Active Model", core.model_name)
        else:
            st.info("No dataset loaded")

        st.divider()

        # Quick actions
        st.header("⚡ Quick Actions")
        if st.button("🔄 Reset to Original Data", use_container_width=True):
            if core.data_loader.df is not None:
                core.reset_to_original()
                for key in list(st.session_state):
                    if key.endswith("_data") or key in ("ts_result", "cluster_result", "cluster_comparison", "anomaly_result"):
                        del st.session_state[key]
                st.session_state.data_loaded = True
                st.session_state.split_done = False
                st.session_state.model_trained = False
                st.rerun()

        if core.model is not None:
            prepare_export(core, 'pipeline', 'sidebar_pipeline')
        if core.df is not None:
            prepare_export(core, 'report', 'sidebar_report')

    # Main tabs
    data, experiments, modeling, predict, analytics = st.tabs(
        ["Data", "Experiments", "Modeling", "Predict", "Advanced analytics"]
    )

    # ==================== TAB 1: UPLOAD DATA ====================
    with guarded_tab(data):
        st.header("📁 Upload Dataset")

        uploaded_file = st.file_uploader(
            "Choose a dataset file",
            type=['csv', 'xlsx', 'xls', 'json', 'parquet', 'arr', 'arff'],
            help="Supported: CSV, Excel, JSON, Parquet, ARR, ARFF. Max 50MB."
        )

        upload_token = hashlib.sha256(uploaded_file.getvalue()).hexdigest() if uploaded_file is not None else None
        if uploaded_file is not None and upload_token != st.session_state.get('loaded_upload_token'):
            with st.spinner("Loading dataset..."):
                try:
                    with temporary_file(uploaded_file.getvalue(), Path(uploaded_file.name).suffix) as tmp_path:
                        result = core.load_file(tmp_path)
                except Exception as error:
                    report_error(str(error))
                    return

                if result["success"]:
                    core.file_path = uploaded_file.name
                    st.session_state.loaded_upload_token = upload_token
                    for export_key in list(st.session_state):
                        if export_key.endswith('_data') or export_key in ('ts_result', 'cluster_result', 'cluster_comparison', 'anomaly_result'):
                            del st.session_state[export_key]
                    st.session_state.data_loaded = True
                    st.session_state.split_done = False
                    st.session_state.model_trained = False
                    st.success(result["message"])

                    # Show preview
                    st.subheader("Data Preview")
                    st.dataframe(result["preview"], use_container_width=True)

                    # Show info
                    info = result["info"]
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Rows", f"{info['rows']:,}")
                    col2.metric("Columns", info['cols'])
                    col3.metric("Missing", f"{info['total_missing']:,}")
                    col4.metric("Duplicates", f"{info['duplicates']:,}")

                    with st.expander("Column Details"):
                        col_info = pd.DataFrame({
                            'Column': info['columns'],
                            'Type': [info['dtypes'][c] for c in info['columns']],
                            'Missing': [info['missing_count'][c] for c in info['columns']],
                            'Missing %': [info['missing_pct'][c] for c in info['columns']]
                        })
                        st.dataframe(col_info, use_container_width=True)
                else:
                    report_error(result["message"])

    # ==================== TAB 2: EXPLORE ====================
    with guarded_tab(data):
        if not st.session_state.data_loaded:
            st.warning("Please upload a dataset first.")
        else:
            st.header("📊 Data Exploration")

            # Data Preview
            with st.expander("📋 Data Preview", expanded=True):
                rows = st.slider("Rows to preview", 5, 100, 10)
                preview = core.get_preview(rows)
                st.dataframe(pd.DataFrame(preview['data'], columns=preview['columns']), use_container_width=True)

            # Charts
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("📈 Charts")
                chart_type = st.selectbox(
                    "Chart Type",
                    ["Histogram", "Box Plot", "Correlation Heatmap", "Missing Values Map",
                     "Target Distribution", "Scatter Plot", "Pair Plot"]
                )

                numeric_cols = core.get_info()['numeric_cols']
                cat_cols = core.get_info()['categorical_cols']
                all_cols = core.get_info()['columns']

                if chart_type in ["Histogram", "Box Plot"]:
                    col = st.selectbox("Column", numeric_cols)
                    if col:
                        if chart_type == "Histogram":
                            bins = st.slider("Bins", 5, 100, 30)
                            fig = plotly_histogram(core.data_loader.df, col, bins)
                        else:
                            fig = plotly_boxplot(core.data_loader.df, col)
                        st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Correlation Heatmap":
                    max_cols = st.slider("Max Columns", 5, 50, 20)
                    fig = plotly_correlation_heatmap(core.data_loader.df, max_cols)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Missing Values Map":
                    fig = plotly_missing_heatmap(core.data_loader.df)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Target Distribution":
                    target = st.selectbox("Target Column", all_cols,
                        index=all_cols.index(core.target_col) if core.target_col in all_cols else 0)
                    fig = plotly_target_distribution(core.data_loader.df, target)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Scatter Plot":
                    x_col = st.selectbox("X Column", numeric_cols)
                    y_col = st.selectbox("Y Column", numeric_cols, index=1 if len(numeric_cols) > 1 else 0)
                    hue_col = st.selectbox("Color By (optional)", ["None"] + cat_cols)
                    if x_col and y_col:
                        fig = plotly_scatter(core.data_loader.df, x_col, y_col,
                            hue_col if hue_col != "None" else None)
                        st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Pair Plot":
                    sel_cols = st.multiselect("Columns (max 5)", numeric_cols, default=numeric_cols[:5])
                    hue = st.selectbox("Color By (optional)", ["None"] + cat_cols)
                    if len(sel_cols) >= 2:
                        plot_df = core.data_loader.df[sel_cols + ([hue] if hue != "None" else [])].dropna()
                        if hue != "None":
                            plot_df[hue] = plot_df[hue].astype(str)
                        fig = px.scatter_matrix(plot_df, color=hue if hue != "None" else None)
                        fig.update_layout(height=600)
                        st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.subheader("📊 Statistics")
                if st.button("Show Statistics"):
                    stats = core.visualizer.get_stats()
                    st.dataframe(stats, use_container_width=True)
                    df_to_csv_download(stats.reset_index(), "statistics.csv")

                st.subheader("🔗 Top Correlations")
                if st.button("Show Top Correlations"):
                    target = st.selectbox("Target (optional)", ["None"] + all_cols, key="corr_target")
                    if target != "None":
                        corr_df = core.visualizer.get_top_correlations(target, 15)
                    else:
                        corr_df = core.visualizer.get_top_correlations(None, 15)
                    st.dataframe(corr_df, use_container_width=True)

                st.subheader("📋 Value Counts")
                vc_col = st.selectbox("Column for Value Counts", cat_cols + numeric_cols)
                if vc_col:
                    vc_df = core.visualizer.get_value_counts(vc_col, 20)
                    st.dataframe(vc_df, use_container_width=True)

    # ==================== TAB 3: CLEAN DATA ====================
    with guarded_tab(data):
        if not st.session_state.data_loaded:
            st.warning("Please upload a dataset first.")
        else:
            st.header("🔧 Data Cleaning")

            # Missing Values Report
            with st.expander("📊 Missing Values Report", expanded=True):
                miss_report = core.get_missing_report()
                if len(miss_report) > 0:
                    st.dataframe(miss_report, use_container_width=True)
                else:
                    st.success("No missing values!")

            # Cleaning Operations
            st.subheader("Cleaning Operations")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**Missing Values**")
                strategy = st.selectbox(
                    "Strategy",
                    ["median", "mean", "mode", "ffill", "bfill", "zero", "unknown", "knn", "iterative", "drop_rows", "drop_cols"]
                )
                if st.button("Apply Missing Handling"):
                    with st.spinner("Processing..."):
                        result = core.handle_missing(strategy)
                        if result["success"]:
                            st.success(result["message"])
                            st.rerun()
                        else:
                            report_error(result["message"])

            with col2:
                st.markdown("**Other Operations**")
                if st.button("🗑️ Remove Duplicates"):
                    result = core.remove_duplicates()
                    if result["success"]:
                        st.success(result["message"])
                        st.rerun()

                if st.button("🏷️ Encode Categorical (Label)"):
                    result = core.encode_categorical()
                    if result["success"]:
                        st.success(result["message"])
                        st.rerun()

                if st.button("🗑️ Remove Constant Columns"):
                    result = core.remove_constant_columns()
                    if result["success"]:
                        st.success(result["message"])
                        st.rerun()

                if st.button("🔄 Fix Data Types"):
                    result = core.fix_dtypes()
                    if result["success"]:
                        st.success(f"Converted: {result['converted']}")
                        st.rerun()

                if st.button("📊 Remove High Cardinality"):
                    result = core.remove_high_cardinality(50)
                    if result["success"]:
                        st.success(f"Removed: {result['removed']}")
                        st.rerun()

            with col3:
                st.markdown("**Outliers**")
                outlier_method = st.selectbox("Method", ["Isolation Forest", "IQR (per column)"])
                if outlier_method == "Isolation Forest":
                    contamination = st.slider("Contamination", 0.01, 0.3, 0.1)
                    if st.button("🔍 Detect Outliers"):
                        result = core.detect_outliers_isolation_forest(contamination)
                        if result["success"]:
                            st.info(f"Found {result['count']} outliers ({result['percent']}%)")
                    if st.button("🗑️ Remove Outliers"):
                        result = core.remove_outliers_isolation_forest(contamination)
                        if result["success"]:
                            st.success(result["message"])
                            st.rerun()

            # Auto Clean
            st.divider()
            st.subheader("✨ Auto Clean")
            target_for_auto = st.selectbox("Target Column (optional)", ["None"] + core.get_info()['columns'])
            if st.button("Run Auto Clean"):
                with st.spinner("Auto cleaning..."):
                    target = target_for_auto if target_for_auto != "None" else None
                    result = core.auto_clean(target)
                    if result["success"]:
                        for step in result["steps"]:
                            st.write(f"• {step}")
                        st.rerun()

    # ==================== TAB 4: FEATURES ====================
    with guarded_tab(modeling):
        if not st.session_state.data_loaded:
            st.warning("Please upload a dataset first.")
        elif not st.session_state.split_done:
            st.warning("Please split data first in the Train Model tab.")
        else:
            st.header("🎯 Feature Engineering")

            # Feature Selection
            st.subheader("📋 Feature Selection")

            col1, col2 = st.columns(2)

            with col1:
                method = st.selectbox(
                    "Selection Method",
                    ["rf", "mutual_info", "anova", "correlation", "rfe", "variance", "manual", "variance_threshold", "select_kbest_anova", "select_kbest_mutual_info"],
                    format_func=lambda x: {
                        "rf": "Random Forest Importance",
                        "mutual_info": "Mutual Information",
                        "anova": "ANOVA F-test",
                        "correlation": "Correlation with Target",
                        "rfe": "Recursive Feature Elimination",
                        "variance": "Remove Constant Columns",
                        "manual": "Manual Selection",
                        "variance_threshold": "Variance Threshold (remove low variance)",
                        "select_kbest_anova": "SelectKBest ANOVA F-test",
                        "select_kbest_mutual_info": "SelectKBest Mutual Information"
                    }[x]
                )

                if method in ["select_kbest_anova", "select_kbest_mutual_info"]:
                    k = st.number_input("Keep Top K Features", 1, len(core.feature_engineer._all_input_names), min(80, len(core.feature_engineer._all_input_names)))
                elif method == "variance_threshold":
                    threshold = st.number_input("Variance Threshold", 0.0, 1.0, 0.001, step=0.001, format="%.4f")
                elif method != "manual" and method != "variance":
                    k = st.number_input("Keep Top K Features", 1, len(core.feature_engineer._all_input_names), min(10, len(core.feature_engineer._all_input_names)))

                if method == "manual":
                    manual_features = st.text_input(
                        "Feature Names (comma-separated)",
                        placeholder="feature1, feature2, feature3"
                    )

                if st.button("Apply Selection"):
                    with st.spinner("Applying selection..."):
                        if method == "manual":
                            features = [f.strip() for f in manual_features.split(",") if f.strip()]
                            result = core.apply_selection("manual", features=features)
                        elif method == "variance":
                            result = core.apply_selection("variance")
                        elif method == "variance_threshold":
                            result = core.apply_variance_threshold(threshold)
                        elif method == "select_kbest_anova":
                            result = core.apply_select_kbest("anova", k)
                        elif method == "select_kbest_mutual_info":
                            result = core.apply_select_kbest("mutual_info", k)
                        else:
                            result = core.apply_selection(method, k)

                        if result["success"]:
                            st.success(f"Selected {result.get('features_remaining', result.get('total', 0))} features")
                            st.rerun()
                        else:
                            report_error(result.get("message", "Failed"))

            with col2:
                if st.button("Show Feature Scores"):
                    if method in ["rf", "mutual_info", "anova", "correlation"]:
                        scores = core.get_feature_scores(method, 20)
                        fig = px.bar(
                            x=scores.values, y=scores.index,
                            orientation='h', title=f"Feature Scores: {method}"
                        )
                        fig.update_layout(height=500)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("This method doesn't provide ranking scores.")

                if st.button("Restore All Features"):
                    result = core.restore_selection()
                    if result["success"]:
                        st.success(f"Restored {result['total']} features")
                        st.rerun()

            # Feature Status
            status = core.get_feature_status()
            st.info(f"Using {status['selected']}/{status['total']} input columns" +
                   (f" | {status['extraction'].upper()} extraction: {len(status['feature_names'])} components" if status['extraction'] else ""))

            # Feature Extraction
            st.divider()
            st.subheader("🧩 Feature Extraction")

            col1, col2 = st.columns(2)
            with col1:
                ext_method = st.selectbox(
                    "Extraction Method",
                    ["pca", "svd", "lda"],
                    format_func=lambda x: {"pca": "PCA", "svd": "Truncated SVD", "lda": "LDA"}[x]
                )
                component_limit = min(len(core.feature_engineer._selected_input_names), len(core.y_train))
                if ext_method == "lda":
                    component_limit = min(component_limit, len(np.unique(core.y_train)) - 1) if core.problem_type == "classification" else 1
                component_limit = max(1, component_limit)
                n_components = st.number_input("Components", 1, component_limit, min(2, component_limit))

                if st.button("Apply Extraction"):
                    with st.spinner("Applying extraction..."):
                        result = core.apply_extraction(ext_method, n_components)
                        if result["success"]:
                            st.success(f"Created {result['n_components']} components")
                            if 'total_variance' in result:
                                st.info(f"Explained variance: {result['total_variance']:.2%}")
                            st.rerun()
                        else:
                            report_error(result.get("message", "Failed"))

            with col2:
                if st.button("Restore Original Features"):
                    result = core.restore_extraction()
                    if result["success"]:
                        st.success("Restored original features")
                        st.rerun()

            # Custom Transformers
            st.divider()
            st.subheader("🔧 Custom Transformers")
            st.info("Add custom transformers for specific columns (e.g., custom feature engineering)")
            
            cust_col1, cust_col2 = st.columns(2)
            with cust_col1:
                trans_name = st.text_input("Transformer Name", placeholder="my_custom_transformer")
                trans_columns = st.text_input("Columns (comma-separated)", placeholder="col1, col2, col3")
            
            with cust_col2:
                trans_code = st.text_area(
                    "Transformer Code (sklearn transformer class)",
                    placeholder="from sklearn.preprocessing import PowerTransformer\n\nclass MyTransformer:\n    def __init__(self):\n        self.transformer = PowerTransformer()\n    def fit(self, X, y=None):\n        self.transformer.fit(X)\n        return self\n    def transform(self, X):\n        return self.transformer.transform(X)",
                    height=150
                )
            
            if st.button("Add Custom Transformer"):
                if trans_name and trans_columns and trans_code:
                    try:
                        # Execute the transformer code to get the class
                        exec_globals = {}
                        exec(trans_code, exec_globals)
                        # Find the class in the executed code
                        transformer_class = None
                        for name, obj in exec_globals.items():
                            if isinstance(obj, type) and hasattr(obj, 'fit') and hasattr(obj, 'transform'):
                                transformer_class = obj
                                break
                        
                        if transformer_class:
                            transformer = transformer_class()
                            columns = [c.strip() for c in trans_columns.split(",")]
                            result = core.add_custom_transformer(trans_name, transformer, columns)
                            if result["success"]:
                                st.success(f"Added transformer '{trans_name}' for columns: {columns}")
                                st.rerun()
                            else:
                                report_error(result.get("message", "Failed"))
                        else:
                            st.error("No valid transformer class found in code")
                    except Exception as e:
                        st.error(f"Error: {e}")
                else:
                    st.error("Please provide name, columns, and transformer code")

            if st.button("Remove All Custom Transformers"):
                result = core.remove_custom_transformers()
                if result["success"]:
                    st.success("Removed all custom transformers")
                    st.rerun()
                else:
                    report_error(result.get("message", "Failed"))

            # Selection Status
            st.divider()
            st.subheader("📊 Selection Status")
            status = core.get_selection_status()
            
            stat_col1, stat_col2, stat_col3 = st.columns(3)
            with stat_col1:
                st.metric("Total Original Features", status['total_original'])
                st.metric("After Manual Selection", status['selected_after_manual'])
            with stat_col2:
                st.metric("Variance Threshold Applied", "Yes" if status['variance_threshold'] else "No")
                st.metric("SelectKBest Applied", "Yes" if status['kbest']['enabled'] else "No")
            with stat_col3:
                st.metric("Custom Transformers", status['custom_transformers'])
                st.metric("Final Features", status['final_features'])
            
            if status['kbest']['enabled']:
                st.info(f"SelectKBest: method={status['kbest']['method']}, k={status['kbest']['k']}")
            if status['extraction']['method']:
                st.info(f"Extraction: {status['extraction']['method']}, components={status['extraction']['components']}")
            
            with st.expander("Final Feature Names"):
                st.write(status['feature_names'])

            # Permutation Importance
            st.divider()
            st.subheader("🔀 Permutation Importance")
            if st.button("Calculate Permutation Importance"):
                with st.spinner("Calculating..."):
                    perm_df = core.get_permutation_importance(15)
                    if not perm_df.empty:
                        fig = px.bar(perm_df.head(15), x='importance', y='feature', orientation='h',
                            error_x='std', title="Permutation Importance")
                        fig.update_layout(height=500)
                        st.plotly_chart(fig, use_container_width=True)
                        st.dataframe(perm_df, use_container_width=True)

    # ==================== TAB 5: TRAIN MODEL ====================
    with guarded_tab(modeling):
        if not st.session_state.data_loaded:
            st.warning("Please upload a dataset first.")
        else:
            st.header("🤖 Train Model")

            # Target Selection
            all_cols = core.get_info()['columns']
            target_col = st.selectbox(
                "Target Column",
                all_cols,
                index=all_cols.index(core.target_col) if core.target_col in all_cols else 0
            )

            # Training Configuration
            col1, col2, col3 = st.columns(3)

            with col1:
                problem_type = st.selectbox(
                    "Problem Type",
                    ["auto", "classification", "regression"],
                    index=0
                )

                from backend.modules.modeling import model_catalog
                task = problem_type
                if task == "auto":
                    task = core.insights_generator._auto_detect_problem_type(target_col)
                model_type = st.selectbox(
                    "Model",
                    list(model_catalog(task))
                )

            with col2:
                test_size = st.slider("Test Size", 0.1, 0.5, 0.2, 0.05)
                use_smote = st.checkbox("Use SMOTE (imbalanced classification)")
                class_weight = st.selectbox("Class Weight", ["none", "balanced"])

            with col3:
                st.markdown("**Hyperparameters**")
                n_estimators = st.slider("n_estimators", 10, 500, 100)
                max_depth = st.slider("max_depth", 1, 50, 10)
                learning_rate = st.slider("learning_rate", 0.01, 1.0, 0.1, 0.01)

            # Preprocessing Options
            st.divider()
            st.subheader("⚙️ Preprocessing Options")
            prep_col1, prep_col2 = st.columns(2)
            with prep_col1:
                scale = st.checkbox("Scale Features", value=True)
                scaler_type = st.selectbox("Scaler", ["standard", "minmax", "robust", "power"], index=0)
            with prep_col2:
                st.info("Robust/Power scalers handle outliers better for medical data")

            # Split & Train
            if st.button("🚀 Split & Train", type="primary", use_container_width=True):
                with st.spinner("Splitting data and training model..."):
                    # Split
                    split_result = core.split_data(
                        target_col,
                        test_size=test_size,
                        scale=scale,
                        scaler_type=scaler_type,
                        problem_type=problem_type
                    )

                    if split_result["success"]:
                        st.session_state.split_done = True
                        st.success(f"Split: {split_result['train_size']} train / {split_result['test_size']} test ({split_result['problem_type']})")

                        # Train
                        hyperparams = {}
                        if model_type in ["Random Forest", "Gradient Boosting", "XGBoost"]:
                            hyperparams["n_estimators"] = n_estimators
                            hyperparams["max_depth"] = max_depth
                        if model_type in ["Gradient Boosting", "XGBoost"]:
                            hyperparams["learning_rate"] = learning_rate
                        if model_type in ["Logistic Regression", "SVM", "SVR"]:
                            hyperparams["C"] = 1.0
                        if model_type == "KNN":
                            hyperparams["n_neighbors"] = 5

                        train_result = core.train(
                            model_type,
                            use_smote=use_smote,
                            class_weight=class_weight if class_weight != "none" else None,
                            **hyperparams
                        )

                        if train_result["success"]:
                            st.session_state.model_trained = True
                            st.success(f"Trained {train_result['model']} in {train_result['elapsed']}s")

                            # Show metrics
                            metrics = core.get_metrics()
                            st.subheader("Model Metrics")
                            if core.problem_type == "classification":
                                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                                mcol1.metric("Accuracy", format_metric(metrics.get('accuracy')))
                                mcol2.metric("Balanced Acc", format_metric(metrics.get('balanced_accuracy')))
                                mcol3.metric("F1 (weighted)", format_metric(metrics.get('f1')))
                                mcol4.metric("ROC-AUC", format_metric(metrics.get('roc_auc')))
                            else:
                                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                                mcol1.metric("R²", format_metric(metrics.get('r2')))
                                mcol2.metric("RMSE", format_metric(metrics.get('rmse')))
                                mcol3.metric("MAE", format_metric(metrics.get('mae')))
                                mcol4.metric("RMSE Skill", format_metric(metrics.get('rmse_skill')))
                        else:
                            report_error(train_result.get("message", "Training failed"))
                    else:
                        report_error(split_result.get("message", "Split failed"))

            # Compare All Models
            st.divider()
            st.subheader("🏆 Compare All Models")
            if st.button("Compare All Models"):
                with st.spinner("Training and comparing all models..."):
                    split_result = core.split_data(target_col, test_size=test_size, scale=scale, scaler_type=scaler_type, problem_type=problem_type)
                    if split_result["success"]:
                        comparison = core.train_all_models(use_smote=use_smote, class_weight=class_weight if class_weight != "none" else None)
                        st.dataframe(comparison, use_container_width=True)

                        # Highlight best
                        best_model = core.model_name
                        st.success(f"Best model: {best_model}")

            # Hyperparameter Tuning
            st.divider()
            st.subheader("🎯 Hyperparameter Tuning")

            tune_method = st.selectbox("Tuning Method", ["Optuna", "GridSearchCV"])
            tune_model = st.selectbox("Model to Tune", [name for name in model_catalog(task) if name in {"Random Forest", "Gradient Boosting", "XGBoost", "Logistic Regression", "SVM", "SVR", "KNN"}])
            n_trials = st.number_input("Trials (Optuna)", 10, 500, 50)
            cv_folds = st.number_input("CV Folds", 2, 10, 3)

            if st.button("Run Hyperparameter Tuning"):
                with st.spinner(f"Running {tune_method}..."):
                    # Need to split first if not done
                    # Reuse identical splits; refresh changed target/task/options.
                    core.split_data(target_col, test_size=test_size, scale=scale, scaler_type=scaler_type, problem_type=problem_type)

                    if tune_method == "Optuna":
                        result = core.tune_with_optuna(tune_model, n_trials=n_trials, cv_folds=cv_folds)
                    else:
                        # Grid search params
                        param_grids = {
                            "Random Forest": {"n_estimators": [50, 100, 200], "max_depth": [5, 10, 20]},
                            "Gradient Boosting": {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 7], "learning_rate": [0.01, 0.1, 0.2]},
                            "Logistic Regression": {"C": [0.01, 0.1, 1, 10, 100]},
                            "SVM": {"C": [0.01, 0.1, 1, 10, 100]},
                            "SVR": {"C": [0.1, 1, 10]},
                            "KNN": {"n_neighbors": [3, 5, 7, 9, 11]},
                        }
                        result = core.tune_with_gridsearch(tune_model, param_grids.get(tune_model, {}), cv_folds=cv_folds)

                    if result["success"]:
                        st.success(f"Best Score: {result['best_score']:.4f}")
                        st.json(result["best_params"])
                    else:
                        report_error(result.get("message", "Tuning failed"))

            # Ensembles
            st.divider()
            st.subheader("🤝 Ensembles")
            trained_models = core.get_trained_models()
            if len(trained_models) < 2:
                st.info("Train at least 2 models to create an ensemble.")
            else:
                is_regression = core.problem_type == "regression"
                method_options = (
                    ["Soft Voting", "Stacking"]
                    if is_regression
                    else ["Hard Voting", "Soft Voting", "Stacking"]
                )
                ensemble_method = st.selectbox(
                    "Ensemble Type", method_options, key="ensemble_method"
                )
                bases = st.multiselect(
                    "Base Models",
                    trained_models,
                    default=trained_models[:3],
                    key="ensemble_bases",
                )

                weights = None
                meta_model = "Logistic Regression"
                ensemble_cv = 5
                if ensemble_method in ("Hard Voting", "Soft Voting"):
                    weights_text = st.text_input(
                        "Weights (comma-separated)",
                        value="1,1,1",
                        key="ensemble_weights",
                    )
                    if weights_text.strip():
                        try:
                            weights = [
                                float(value)
                                for value in weights_text.split(",")
                                if value.strip() != ""
                            ]
                        except ValueError:
                            st.error("Weights must be numbers separated by commas.")
                else:
                    meta_model = st.selectbox(
                        "Meta Learner",
                        list(model_catalog(core.problem_type)),
                        key="ensemble_meta",
                    )
                    ensemble_cv = st.number_input(
                        "Stacking CV Folds", 2, 10, 5, key="ensemble_cv"
                    )

                weights_valid = weights is None or len(weights) == len(bases)
                if weights is not None and not weights_valid:
                    st.warning("Weights must match the number of base models.")

                if st.button(
                    "Train Ensemble",
                    type="primary",
                    disabled=len(bases) < 2 or not weights_valid,
                ):
                    method_key = (
                        "hard"
                        if ensemble_method == "Hard Voting"
                        else "soft"
                        if ensemble_method == "Soft Voting"
                        else "stack"
                    )
                    with st.spinner("Training ensemble..."):
                        result = core.train_ensemble(
                            method_key,
                            bases,
                            weights=weights,
                            meta_model=meta_model,
                            cv=int(ensemble_cv),
                        )
                        if result["success"]:
                            st.success(f"Ensemble trained: {result['model']}")
                            st.session_state.model_trained = True
                            metrics = core.get_metrics()
                            if core.problem_type == "classification":
                                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                                mcol1.metric("Accuracy", format_metric(metrics.get("accuracy")))
                                mcol2.metric("Balanced Acc", format_metric(metrics.get("balanced_accuracy")))
                                mcol3.metric("Macro F1", format_metric(metrics.get("macro_f1")))
                                mcol4.metric("ROC-AUC", format_metric(metrics.get("roc_auc")))
                            else:
                                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                                mcol1.metric("R²", format_metric(metrics.get("r2")))
                                mcol2.metric("RMSE", format_metric(metrics.get("rmse")))
                                mcol3.metric("MAE", format_metric(metrics.get("mae")))
                                mcol4.metric("RMSE Skill", format_metric(metrics.get("rmse_skill")))
                            st.rerun()
                        else:
                            report_error(result.get("message", "Ensemble training failed"))

    # ==================== TAB 6: EVALUATE ====================
    with guarded_tab(modeling):
        if not st.session_state.model_trained:
            st.warning("Please train a model first.")
        elif core.feature_engineer._raw_test is None:
            st.info("Imported model: no holdout data. Use Predict with new records.")
        else:
            st.header("📈 Model Evaluation")

            # Model Selector
            trained_models = core.get_trained_models()
            if len(trained_models) > 1:
                selected_model = st.selectbox("Select Model", trained_models, index=trained_models.index(core.model_name))
                if st.button("Load Model"):
                    core.select_model(selected_model)
                    st.success(f"Loaded {selected_model}")
                    st.rerun()

            # Metrics
            st.subheader("📊 Metrics")
            metrics = core.get_metrics()

            if core.problem_type == "classification":
                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                mcol1.metric("Accuracy", format_metric(metrics.get('accuracy')))
                mcol2.metric("Balanced Accuracy", format_metric(metrics.get('balanced_accuracy')))
                mcol3.metric("Macro F1", format_metric(metrics.get('macro_f1')))
                mcol4.metric("ROC-AUC", format_metric(metrics.get('roc_auc')))

                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                mcol1.metric("Precision", format_metric(metrics.get('precision')))
                mcol2.metric("Recall", format_metric(metrics.get('recall')))
                mcol3.metric("F1 (weighted)", format_metric(metrics.get('f1')))
                mcol4.metric("Majority Baseline", format_metric(metrics.get('majority_baseline_accuracy')))

                with st.expander("Classification Report"):
                    st.text(metrics.get('classification_report', 'N/A'))
            else:
                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                mcol1.metric("R²", format_metric(metrics.get('r2')))
                mcol2.metric("RMSE", format_metric(metrics.get('rmse')))
                mcol3.metric("MAE", format_metric(metrics.get('mae')))
                mcol4.metric("RMSE Skill", format_metric(metrics.get('rmse_skill')))

                mcol1, mcol2 = st.columns(2)
                mcol1.metric("Baseline MAE", format_metric(metrics.get('baseline_mae')))
                mcol2.metric("Baseline RMSE", format_metric(metrics.get('baseline_rmse')))

            # Visualizations
            st.divider()
            st.subheader("📈 Visualizations")

            viz_col1, viz_col2 = st.columns(2)

            with viz_col1:
                if core.problem_type == "classification":
                    if st.button("Confusion Matrix"):
                        cm = core.get_confusion_matrix()
                        fig = plotly_confusion_matrix(cm["matrix"], cm["labels"])
                        st.plotly_chart(fig, use_container_width=True)

                    if st.button("ROC Curve"):
                        try:
                            from sklearn.metrics import roc_curve
                            core.model_trainer._compute_predictions()
                            fpr, tpr, _ = roc_curve(core.feature_engineer.y_test, core.model_trainer.y_proba[:, 1])
                            fig = plotly_roc_curve(fpr, tpr)
                            st.plotly_chart(fig, use_container_width=True)
                        except Exception:
                            report_error("ROC requires binary classification with probabilities")

                    if st.button("Precision-Recall Curve"):
                        try:
                            from sklearn.metrics import precision_recall_curve
                            precision, recall, _ = precision_recall_curve(core.feature_engineer.y_test, core.model_trainer.y_proba[:, 1])
                            fig = plotly_precision_recall(precision, recall)
                            st.plotly_chart(fig, use_container_width=True)
                        except Exception:
                            report_error("PR curve requires binary classification with probabilities")
                else:
                    if st.button("Residuals Plot"):
                        core.model_trainer._compute_predictions()
                        fig = plotly_residuals(core.model_trainer.y_pred, core.feature_engineer.y_test)
                        st.plotly_chart(fig, use_container_width=True)

            with viz_col2:
                if st.button("Feature Importance"):
                    fig = plotly_feature_importance(core.feature_importance)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No feature importance available")

                if st.button("Learning Curve"):
                    try:
                        from sklearn.model_selection import learning_curve
                        train_sizes, train_scores, test_scores = learning_curve(
                            core.model, core.feature_engineer._raw_train, core.feature_engineer.y_train,
                            train_sizes=np.linspace(0.5, 1.0, 5), cv=core.model_trainer._cv_splitter(5), n_jobs=1,
                            error_score="raise",
                            scoring="accuracy" if core.problem_type == "classification" else "r2"
                        )
                        fig = plotly_learning_curve(train_sizes, train_scores, test_scores)
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        report_error(f"Learning curve failed: {e}")

                pd_features = [name for name in core.feature_engineer._selected_input_names
                               if name in core.feature_engineer._numeric_columns]
                if pd_features:
                    feat = st.selectbox("Partial dependence feature", pd_features)
                    if st.button("Partial Dependence"):
                        image = core.plot_partial_dependence([feat])
                        st.image(base64.b64decode(image))
                else:
                    st.info("Partial dependence needs a selected numeric input.")

            # Cross Validation
            st.divider()
            st.subheader("🔍 Cross-Validation")
            cv_col1, cv_col2 = st.columns(2)
            
            with cv_col1:
                if st.button("Run Cross-Validation"):
                    with st.spinner("Running CV..."):
                        cv = core.get_cross_val_score(5)
                        st.metric(f"Mean {cv['metric'].upper()}", f"{cv['mean']:.4f}")
                        st.metric("Std", f"{cv['std']:.4f}")
                        st.write("Fold Scores:", [f"{s:.4f}" for s in cv['scores']])
                        if 'warning' in cv:
                            st.warning(cv['warning'])
            
            with cv_col2:
                if st.button("Run Nested Cross-Validation"):
                    with st.spinner("Running Nested CV (this takes longer)..."):
                        try:
                            nested_cv = core.nested_cross_validate(outer_folds=5, inner_folds=3)
                            st.success("Nested CV Complete!")
                            for k, v in nested_cv.get('metrics', {}).items():
                                st.metric(k.capitalize(), f"{v['mean']:.4f} ± {v['std']:.4f}")
                        except Exception as e:
                            report_error(f"Nested CV failed: {e}")

            # Threshold Optimization (Classification only)
            if core.problem_type == "classification":
                st.divider()
                st.subheader("🎯 Threshold Optimization")
                
                thresh_col1, thresh_col2 = st.columns(2)
                with thresh_col1:
                    thresh_metric = st.selectbox(
                        "Optimize for",
                        ["accuracy", "f1", "f1_macro", "precision", "recall", "balanced_accuracy"],
                        format_func=lambda x: x.replace("_", " ").title()
                    )
                with thresh_col2:
                    if st.button("Optimize Threshold"):
                        with st.spinner("Optimizing threshold..."):
                            try:
                                result = core.optimize_threshold(thresh_metric)
                                st.success(f"Best threshold: {result['best_threshold']:.3f}")
                                st.metric(f"Training CV {thresh_metric.replace('_', ' ').title()}", f"{result['best_score']:.4f}")
                                
                                st.write("**Holdout metrics at the chosen threshold**")
                                for k, v in result['predictions_at_best'].items():
                                    st.metric(k.capitalize(), f"{v:.4f}")
                                
                                # Show threshold vs score plot
                                df_thresh = pd.DataFrame(result['all_results'])
                                fig = px.line(df_thresh, x='threshold', y='score', 
                                    title=f"Threshold vs {thresh_metric.capitalize()}")
                                st.plotly_chart(fig, use_container_width=True)
                            except Exception as e:
                                report_error(f"Threshold optimization failed: {e}")

            # Misclassified
            if core.problem_type == "classification":
                st.divider()
                st.subheader("⚠️ Misclassified Samples")
                mis_df = core.get_misclassified_samples(30)
                if len(mis_df) > 0:
                    st.dataframe(mis_df, use_container_width=True)
                    df_to_csv_download(mis_df, "misclassified_samples.csv")
                else:
                    st.success("No misclassified samples!")

    # ==================== TAB 7: PREDICT ====================
    with guarded_tab(predict):
        if not st.session_state.model_trained:
            st.warning("Please train a model first.")
        else:
            st.header("🔮 Make Predictions")

            predict_mode = st.radio(
                "Prediction Mode",
                (["Manual Input", "Test Record Comparison", "Full Test Set", "Batch CSV"] if core.feature_engineer._raw_test is not None else ["Manual Input", "Batch CSV"]),
                horizontal=True
            )

            if predict_mode == "Manual Input":
                st.subheader("Manual Input Form")
                schema = core.get_input_form_schema()

                if schema:
                    inputs = {}
                    cols = st.columns(2)
                    for i, field in enumerate(schema):
                        with cols[i % 2]:
                            if field["type"] == "categorical":
                                inputs[field["name"]] = st.selectbox(
                                    field["name"], field.get("options") or ["Unknown"], key=f"pred_{field['name']}"
                                )
                            else:
                                inputs[field["name"]] = st.number_input(
                                    field["name"], value=float(field.get("mean", 0)), key=f"pred_{field['name']}"
                                )

                    if st.button("🔮 Predict", type="primary"):
                        result = core.predict(inputs)
                        st.success(f"Prediction: **{result['prediction']}**")
                        if 'confidence' in result:
                            st.metric("Confidence", f"{result['confidence']:.2%}")
                        if 'probabilities' in result:
                            st.write("Probabilities:")
                            for k, v in result['probabilities'].items():
                                st.write(f"  • {k}: {v:.2%}")

            elif predict_mode == "Test Record Comparison":
                st.subheader("Test Record Comparison")

                n_test = len(core.feature_engineer.y_test)
                test_idx = st.number_input("Test Record Index", 0, n_test - 1, 0)

                if st.button("🔮 Predict & Compare"):
                    # Get test record
                    test_row = core.feature_engineer._raw_test.iloc[[test_idx]].to_dict('records')[0]

                    # Predict
                    result = core.predict(test_row)

                    # Get actual
                    if core.problem_type == "classification":
                        actual = core.feature_engineer.target_encoder.inverse_transform([core.feature_engineer.y_test[test_idx]])[0]
                    else:
                        actual = core.feature_engineer.y_test[test_idx]

                    # Display
                    col1, col2 = st.columns(2)
                    col1.metric("Prediction", result['prediction'])
                    col2.metric("Actual", actual)

                    if core.problem_type == "classification":
                        match = result['prediction'] == actual
                        st.metric("Match", "✅ YES" if match else "❌ NO")
                        if 'confidence' in result:
                            st.metric("Confidence", f"{result['confidence']:.2%}")

                    with st.expander("Input Features"):
                        st.json(test_row)

            elif predict_mode == "Full Test Set":
                st.subheader("Full Test Set Predictions")

                limit = st.number_input("Limit", 1, len(core.feature_engineer.y_test), min(50, len(core.feature_engineer.y_test)))

                if st.button("Generate Predictions"):
                    with st.spinner("Predicting..."):
                        pred_df = core.predict_on_test_set(list(range(limit)))
                        st.dataframe(pred_df, use_container_width=True)
                        df_to_csv_download(pred_df, "test_predictions.csv")

            elif predict_mode == "Batch CSV":
                st.subheader("Batch Prediction from CSV")

                batch_file = st.file_uploader("Upload CSV for batch prediction", type=['csv'])

                if batch_file is not None:
                    batch_df = pd.read_csv(batch_file)
                    st.write("Preview:")
                    st.dataframe(batch_df.head(), use_container_width=True)

                    if st.button("Run Batch Prediction"):
                        with st.spinner("Predicting..."):
                            with temporary_file(batch_file.getvalue(), '.csv') as in_path:
                                result_df = core.predict_from_csv(in_path)
                            st.success(f"Predictions complete: {len(result_df)} rows")
                            st.dataframe(result_df, use_container_width=True)
                            df_to_csv_download(result_df, "batch_predictions.csv")

    # ==================== TAB 8: INSIGHTS ====================
    with guarded_tab(data):
        if not st.session_state.data_loaded:
            st.warning("Please upload a dataset first.")
        else:
            st.header("💡 Data Insights")

            if st.button("✨ Generate Insights", type="primary"):
                with st.spinner("Generating insights..."):
                    insights = core.generate_insights()
                    for insight in insights:
                        st.write(insight)

            st.divider()

            # Health Score
            st.subheader("📊 Dataset Health Score")
            if st.button("Show Health Score"):
                health = core.get_dataset_health_score()

                col1, col2 = st.columns([1, 3])
                with col1:
                    # Grade color
                    grade_colors = {'A': '🟢', 'B': '🟡', 'C': '🟠', 'D': '🔴', 'F': '🔴'}
                    st.metric("Score", f"{health['score']}/100")
                    st.metric("Grade", f"{grade_colors.get(health['grade'], '⚪')} {health['grade']}")

                with col2:
                    if health['issues']:
                        for issue in health['issues']:
                            st.warning(f"⚠️ {issue}")
                    else:
                        st.success("✅ No issues detected!")

                # Progress bars
                info = core.get_info()
                total_cells = info['rows'] * info['cols']
                missing_pct = (info['total_missing'] / total_cells * 100) if total_cells > 0 else 0
                dup_pct = (info['duplicates'] / info['rows'] * 100) if info['rows'] > 0 else 0

                st.write("**Completeness**")
                st.progress(max(0, 1 - missing_pct / 100))
                st.write(f"{100 - missing_pct:.1f}% complete")

                st.write("**Uniqueness**")
                st.progress(max(0, 1 - dup_pct / 100))
                st.write(f"{100 - dup_pct:.1f}% unique")

            # Model Card
            if st.session_state.model_trained:
                st.divider()
                st.subheader("📋 Model Card")
                if st.button("Generate Model Card"):
                    card = core.generate_model_card()
                    st.json(card)

    # ==================== TAB 9: VALIDATION ====================
    with guarded_tab(data):
        if not st.session_state.data_loaded:
            st.warning("Please upload a dataset first.")
        else:
            st.header("✅ Pipeline Validation")

            col1, col2, col3 = st.columns(3)

            with col1:
                if st.button("🔍 Validate Pipeline", type="primary"):
                    with st.spinner("Validating..."):
                        result = core.validate_pipeline()
                        if result['valid']:
                            st.success("✅ Pipeline Valid")
                        else:
                            report_error("❌ Pipeline Invalid")

                        for err in result['errors']:
                            report_error(f"❌ {err}")
                        for warn in result['warnings']:
                            st.warning(f"⚠️ {warn}")

            with col2:
                if st.button("🚀 Validate for Deployment"):
                    with st.spinner("Validating..."):
                        result = core.validate_before_deployment()
                        if result['valid']:
                            st.success("✅ Ready for Deployment")
                        else:
                            report_error("❌ Not Ready for Deployment")

                        for err in result['errors']:
                            report_error(f"❌ {err}")
                        for warn in result['warnings']:
                            st.warning(f"⚠️ {warn}")
                        if 'prediction_test' in result:
                            st.info(f"Prediction Test: {result['prediction_test']}")

            with col3:
                if st.button("📊 Data Quality Report"):
                    with st.spinner("Generating..."):
                        report = core.get_data_quality_report()
                        st.metric("Quality Score", f"{report['quality_score']}/100 ({report['quality_grade']})")
                        st.metric("Rows", f"{report['shape'][0]:,}")
                        st.metric("Columns", report['shape'][1])
                        st.metric("Missing", f"{sum(report['missing'].values()):,}")
                        st.metric("Duplicates", f"{report['duplicates']:,}")

                        if report['constant_columns']:
                            st.warning(f"Constant columns: {report['constant_columns']}")
                        if report['high_cardinality']:
                            st.warning(f"High cardinality: {report['high_cardinality']}")
                        if report['issues']:
                            for issue in report['issues']:
                                st.warning(f"⚠️ {issue}")

            # Export/Import
            st.divider()
            st.subheader("📦 Export / Import")

            exp_col1, exp_col2, exp_col3 = st.columns(3)

            with exp_col1:
                if core.model is not None:
                    prepare_export(core, 'pipeline', 'validation_pipeline')
            with exp_col2:
                st.download_button('Download cleaned CSV', core.df.to_csv(index=False).encode('utf-8-sig'), 'datayab_cleaned.csv', 'text/csv')
            with exp_col3:
                prepare_export(core, 'report', 'validation_report')
            st.subheader('Import model package')
            st.caption('Only open trusted joblib files: they can execute code. Imported models support prediction; they contain no holdout dataset.')
            import_file = st.file_uploader('Trusted .joblib pipeline', type=['joblib'])
            trusted = st.checkbox('I trust this model file')
            if st.button('Import Pipeline', disabled=import_file is None or not trusted):
                try:
                    with temporary_file(import_file.getvalue(), '.joblib') as path:
                        result = core.load_pipeline(path)
                    if result.get('success'):
                        st.session_state.model_trained = True
                        st.session_state.split_done = False
                        st.rerun()
                    else:
                        report_error(result.get('message', 'Import failed'))
                except Exception as error:
                    report_error(str(error))

    # ==================== ADVANCED ANALYTICS ====================
    with guarded_tab(analytics):
        st.header("Time Series")
        st.caption("Analysis uses a separate copy sorted by time. Use unique, regularly spaced dates. Forecasts have not been validated on a time-ordered holdout.")
        if core.df is None:
            st.info("Upload a dataset first.")
        else:
            numeric = core.df.select_dtypes(include=np.number).columns.tolist()
            dates = core.advanced_analytics.detect_time_column()
            if not dates or not numeric:
                st.info("Need a date column and a numeric value column.")
            else:
                date = st.selectbox("Date column", dates, key="ts_date")
                value = st.selectbox("Value column", numeric, key="ts_value")
                method = st.selectbox("Analysis", ["Decomposition", "ARIMA forecast", "Stationarity (ADF)"])
                period = st.number_input("Seasonal period", 2, 1000, 12)
                steps = st.number_input("Forecast steps", 1, 1000, 12)
                if st.button("Run time series analysis"):
                    try:
                        from backend.modules.data_loader import DataLoader
                        from backend.modules.advanced_analytics import AdvancedAnalytics
                        loader = DataLoader()
                        frame = core.df[[date, value]].copy()
                        frame.index = pd.to_datetime(frame.pop(date), errors='raise')
                        frame = frame.sort_index()
                        if frame.index.has_duplicates or frame.index.hasnans:
                            raise ValueError("Dates must be unique and present. Aggregate duplicates first.")
                        if len(frame) < 3 or pd.infer_freq(frame.index) is None:
                            raise ValueError("Use regular time intervals; fill or aggregate missing intervals first.")
                        if not np.isfinite(frame[value]).all():
                            raise ValueError("Series values must be finite with no missing observations.")
                        loader.df = frame
                        aa = AdvancedAnalytics(loader)
                        if method == "Decomposition":
                            result = aa.time_series_decomposition(value, int(period))
                            if result.get('success'):
                                result['table'] = pd.DataFrame(result['decomposition'], index=frame.index)
                        elif method == "ARIMA forecast":
                            result = aa.forecast_arima(value, int(steps), (1, 1, 1))
                            if result.get('success'):
                                ci = np.asarray(result['confidence_intervals'])
                                result['table'] = pd.DataFrame({'forecast': result['forecast'], 'lower_95': ci[:, 0], 'upper_95': ci[:, 1]}, index=result['future_dates'])
                        else:
                            from statsmodels.tsa.stattools import adfuller
                            stat, pv, *_ = adfuller(frame[value])
                            result = {'success': True, 'ADF statistic': stat, 'p-value': pv}
                        if not result.get('success'): raise ValueError(result.get('message'))
                        st.session_state.ts_result = result
                    except Exception as error:
                        report_error(str(error))
                result = st.session_state.get('ts_result')
                if result:
                    if 'table' in result:
                        st.line_chart(result['table'])
                        df_to_csv_download(result['table'].reset_index(), 'time_series.csv')
                    st.json({k: v for k, v in result.items() if k not in ('table', 'decomposition')})
                    st.caption("ADF p < 0.05 provides evidence against a unit root, not proof of forecast accuracy.")

    with guarded_tab(analytics):
        st.header("Clustering")
        st.caption(
            "Clustering uses numeric features and excludes incomplete rows. DBSCAN labels noise as -1 "
            "and scores its assigned rows only. Silhouette uses at most 2,000 rows."
        )
        if core.df is None:
            st.info("Upload a dataset first.")
        else:
            numeric = core.df.select_dtypes(include=np.number).columns.tolist()
            features = st.multiselect("Clustering features", numeric, default=numeric[:5])
            method = st.selectbox("Clustering method", ["K-Means", "DBSCAN", "Hierarchical", "Gaussian mixture"])
            scaling_options = {"Standard": "standard", "Min–Max": "minmax", "Robust": "robust"}
            scaling = scaling_options[st.selectbox("Clustering scaling", list(scaling_options))]
            count = int(st.number_input("Number of clusters", 2, 30, 3))
            with st.expander("DBSCAN and hierarchical settings"):
                eps = st.number_input("DBSCAN epsilon", .01, 100., .5, step=.01)
                minimum = int(st.number_input("DBSCAN minimum samples", 2, 1000, 5))
                linkage = st.selectbox("Hierarchical linkage", ["ward", "average", "complete", "single"])
            aa = core.advanced_analytics
            run_col, compare_col = st.columns(2)
            if run_col.button("Run clustering", disabled=not features):
                try:
                    methods = {
                        "K-Means": lambda: aa.run_kmeans(features, count, scaling=scaling),
                        "DBSCAN": lambda: aa.run_dbscan(features, eps, minimum, scaling=scaling),
                        "Hierarchical": lambda: aa.run_hierarchical(features, count, linkage, scaling=scaling),
                        "Gaussian mixture": lambda: aa.run_gmm(features, count, scaling=scaling),
                    }
                    result = methods[method]()
                    if not result["success"]:
                        raise ValueError(result["message"])
                    st.session_state.cluster_result = (result, method)
                except Exception as error:
                    report_error(str(error))
            if compare_col.button("Compare clustering methods", disabled=not features):
                try:
                    result = aa.compare_clustering(
                        features, scaling=scaling, n_clusters=count, eps=eps,
                        min_samples=minimum, linkage=linkage,
                    )
                    st.session_state.cluster_comparison = (result, tuple(features))
                except Exception as error:
                    report_error(str(error))
            if st.session_state.get("cluster_result"):
                result, fitted_method = st.session_state.cluster_result
                selected = result["columns_used"]
                st.caption(f"{fitted_method} · {result['scaling']} scaling · {', '.join(selected)}")
                frame = result["result_df"]
                view = frame.sample(min(5000, len(frame)), random_state=42).copy()
                view["cluster"] = view["cluster"].astype(str)
                if len(selected) > 1:
                    fig = px.scatter(view, x=selected[0], y=selected[1], color="cluster")
                else:
                    fig = px.histogram(view, x=selected[0], color="cluster")
                st.plotly_chart(fig, use_container_width=True)
                hidden = {"result_df", "labels", "probabilities", "covariances"}
                st.json({key: value for key, value in result.items() if key not in hidden})
                df_to_csv_download(frame, "cluster_assignments.csv")
            if st.session_state.get("cluster_comparison"):
                result, selected = st.session_state.cluster_comparison
                st.caption(
                    f"Comparison with k={result['optimal_k']} · {result['scaling']} scaling · {', '.join(selected)}"
                )
                for name, message in result["errors"].items():
                    st.warning(f"{name}: {message}")
                names = {"kmeans": "K-Means", "hierarchical": "Hierarchical", "gmm": "Gaussian mixture", "dbscan": "DBSCAN"}
                rows = [
                    {"method": names[name], **{key: value for key, value in metrics.items() if key != "cluster_sizes"}}
                    for name, metrics in result["comparison"].items()
                ]
                if rows:
                    comparison = pd.DataFrame(rows)
                    st.dataframe(comparison, hide_index=True)
                    df_to_csv_download(comparison, "clustering_comparison.csv")

    with guarded_tab(analytics):
        st.header("Anomaly Detection")
        st.caption("Flags are prompts for investigation. Incomplete rows are excluded and the working table stays intact. Z-score and IQR flag a row when any selected feature is unusual.")
        if core.df is None:
            st.info("Upload a dataset first.")
        else:
            numeric = core.df.select_dtypes(include=np.number).columns.tolist()
            features = st.multiselect("Anomaly features", numeric, default=numeric[:5])
            method = st.selectbox("Anomaly method", ["Isolation Forest", "Local Outlier Factor", "One-Class SVM", "Z-score", "IQR"])
            fraction = st.slider("Expected anomaly fraction", .01, .5, .1)
            neighbors = st.number_input("LOF neighbors", 2, 1000, 20)
            if st.button("Detect anomalies", key='advanced_anomalies'):
                try:
                    if not features: raise ValueError("Select numeric features first.")
                    if not np.isfinite(core.df[features].dropna()).all().all(): raise ValueError("Clean infinite values first.")
                    aa = core.advanced_analytics
                    methods = {"Isolation Forest": lambda: aa.detect_anomalies_isolation_forest(features, fraction), "Local Outlier Factor": lambda: aa.detect_anomalies_lof(features, int(neighbors), fraction), "One-Class SVM": lambda: aa.detect_anomalies_one_class_svm(features, fraction), "Z-score": lambda: aa.detect_anomalies_zscore(features), "IQR": lambda: aa.detect_anomalies_iqr(features)}
                    result = methods[method]()
                    if not result.get('success'): raise ValueError(result.get('message'))
                    st.session_state.anomaly_result = (result, features)
                except Exception as error:
                    report_error(str(error))
            if st.session_state.get('anomaly_result'):
                result, selected = st.session_state.anomaly_result
                frame = result['result_df']
                st.metric("Flagged records", result['n_anomalies'])
                st.metric("Flagged percentage", f"{result['anomaly_pct']:.2f}%")
                df_to_csv_download(frame.loc[frame['is_anomaly']], 'anomaly_records.csv')
                df_to_csv_download(frame, 'all_scored_records.csv')

    with guarded_tab(experiments):
        render_experiment(core)


if __name__ == "__main__":
    main()
