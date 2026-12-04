"""Advanced analytics module: time series, clustering, anomaly detection."""

from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy import stats
from scipy.signal import find_peaks


class AdvancedAnalytics:
    """Advanced analytics for tabular data: time series, clustering, anomaly detection."""

    def __init__(self, data_loader):
        self.dl = data_loader

    def _require_data(self):
        if self.dl.df is None:
            raise ValueError("No dataset loaded.")

    # ==================== TIME SERIES ANALYSIS ====================

    def detect_time_column(self) -> List[str]:
        """Detect potential time/date columns."""
        self._require_data()
        time_cols = []
        for col in self.dl.df.columns:
            if pd.api.types.is_datetime64_any_dtype(self.dl.df[col]):
                time_cols.append(col)
            elif self.dl.df[col].dtype == 'object':
                # Try to parse as datetime
                try:
                    pd.to_datetime(self.dl.df[col].dropna().iloc[:100])
                    time_cols.append(col)
                except:
                    pass
        return time_cols

    def set_time_index(self, time_col: str) -> Dict:
        """Set a column as time index for time series analysis."""
        self._require_data()
        if time_col not in self.dl.df.columns:
            return {"success": False, "message": f"Column '{time_col}' not found"}

        try:
            df = self.dl.df.copy()
            df[time_col] = pd.to_datetime(df[time_col])
            df = df.set_index(time_col).sort_index()
            self.dl.df = df
            self.dl._log(f"Set '{time_col}' as time index")
            return {"success": True, "message": f"Time index set to '{time_col}'", "shape": df.shape}
        except Exception as e:
            return {"success": False, "message": f"Failed to set time index: {e}"}

    def resample_time_series(self, rule: str, agg: str = "mean") -> Dict:
        """Resample time series data."""
        self._require_data()
        if not isinstance(self.dl.df.index, pd.DatetimeIndex):
            return {"success": False, "message": "DataFrame must have DatetimeIndex"}

        try:
            numeric_cols = self.dl.df.select_dtypes(include=np.number).columns
            if len(numeric_cols) == 0:
                return {"success": False, "message": "No numeric columns to resample"}

            if agg == "mean":
                resampled = self.dl.df[numeric_cols].resample(rule).mean()
            elif agg == "sum":
                resampled = self.dl.df[numeric_cols].resample(rule).sum()
            elif agg == "last":
                resampled = self.dl.df[numeric_cols].resample(rule).last()
            elif agg == "first":
                resampled = self.dl.df[numeric_cols].resample(rule).first()
            elif agg == "ohlc":
                resampled = self.dl.df[numeric_cols].resample(rule).ohlc()
            else:
                return {"success": False, "message": f"Unknown aggregation: {agg}"}

            self.dl.df = resampled
            self.dl._log(f"Resampled to {rule} using {agg}")
            return {"success": True, "message": f"Resampled to {rule}", "shape": resampled.shape}
        except Exception as e:
            return {"success": False, "message": f"Resample failed: {e}"}

    def time_series_decomposition(self, column: str, period: int = None) -> Dict:
        """Decompose time series into trend, seasonal, residual."""
        self._require_data()
        if not isinstance(self.dl.df.index, pd.DatetimeIndex):
            return {"success": False, "message": "DataFrame must have DatetimeIndex"}
        if column not in self.dl.df.columns:
            return {"success": False, "message": f"Column '{column}' not found"}

        try:
            from statsmodels.tsa.seasonal import seasonal_decompose

            series = self.dl.df[column].dropna()
            if period is None:
                # Auto-detect period based on frequency
                freq = pd.infer_freq(series.index)
                if freq:
                    if 'D' in freq: period = 7  # Weekly
                    elif 'H' in freq: period = 24  # Daily
                    elif 'M' in freq: period = 12  # Yearly
                    elif 'Q' in freq: period = 4  # Yearly
                    else: period = 12
                else:
                    period = min(12, len(series) // 2)

            if len(series) < 2 * period:
                return {"success": False, "message": f"Need at least {2*period} observations for period {period}"}

            decomposition = seasonal_decompose(series, model='additive', period=period)

            result_df = pd.DataFrame({
                'observed': decomposition.observed,
                'trend': decomposition.trend,
                'seasonal': decomposition.seasonal,
                'residual': decomposition.resid
            })

            return {
                "success": True,
                "decomposition": result_df.to_dict(orient='list'),
                "period": period,
                "message": f"Decomposed with period={period}"
            }
        except ImportError:
            return {"success": False, "message": "statsmodels required for decomposition. Install: pip install statsmodels"}
        except Exception as e:
            return {"success": False, "message": f"Decomposition failed: {e}"}

    def detect_seasonality(self, column: str, max_lag: int = 50) -> Dict:
        """Detect seasonality using autocorrelation."""
        self._require_data()
        if column not in self.dl.df.columns:
            return {"success": False, "message": f"Column '{column}' not found"}

        series = self.dl.df[column].dropna()
        if len(series) < 20:
            return {"success": False, "message": "Need at least 20 observations"}

        # Compute autocorrelation
        acf_values = []
        for lag in range(1, min(max_lag, len(series)//2)):
            corr = series.autocorr(lag=lag)
            if not np.isnan(corr):
                acf_values.append({"lag": lag, "autocorr": corr})

        # Find peaks in ACF
        acf_array = np.array([x['autocorr'] for x in acf_values])
        peaks, _ = find_peaks(acf_array, height=0.3, distance=5)

        seasonal_periods = [acf_values[p]['lag'] for p in peaks if acf_values[p]['autocorr'] > 0.3]

        return {
            "success": True,
            "acf": acf_values,
            "seasonal_periods": seasonal_periods,
            "message": f"Detected seasonal periods: {seasonal_periods}" if seasonal_periods else "No strong seasonality detected"
        }

    def forecast_arima(self, column: str, steps: int = 10, order: Tuple = None) -> Dict:
        """Simple ARIMA forecasting."""
        self._require_data()
        if column not in self.dl.df.columns:
            return {"success": False, "message": f"Column '{column}' not found"}

        try:
            from statsmodels.tsa.arima.model import ARIMA

            series = self.dl.df[column].dropna()
            if len(series) < 30:
                return {"success": False, "message": "Need at least 30 observations for ARIMA"}

            # Auto-select order if not provided
            if order is None:
                # Simple heuristic
                order = (1, 1, 1)

            model = ARIMA(series, order=order)
            fitted = model.fit()

            forecast = fitted.forecast(steps=steps)
            conf_int = fitted.get_forecast(steps=steps).conf_int()

            # Create future dates
            last_date = series.index[-1]
            if isinstance(series.index, pd.DatetimeIndex):
                freq = pd.infer_freq(series.index) or 'D'
                future_dates = pd.date_range(start=last_date, periods=steps+1, freq=freq)[1:]
            else:
                future_dates = range(len(series), len(series) + steps)

            return {
                "success": True,
                "forecast": forecast.tolist(),
                "confidence_intervals": conf_int.values.tolist(),
                "future_dates": [str(d) for d in future_dates],
                "aic": fitted.aic,
                "order": order
            }
        except ImportError:
            return {"success": False, "message": "statsmodels required for ARIMA. Install: pip install statsmodels"}
        except Exception as e:
            return {"success": False, "message": f"ARIMA failed: {e}"}

    # ==================== CLUSTERING ====================

    def _clustering_data(self, columns, scaling, minimum_rows):
        self._require_data()
        frame = self.dl.df
        if columns is None:
            columns = frame.select_dtypes(include=np.number).columns.tolist()
        if not columns:
            raise ValueError("Select at least one numeric clustering feature")
        data = frame[columns]
        keep = data.notna().all(axis=1).to_numpy()
        retained = frame.iloc[keep].copy()
        values = data.iloc[keep].to_numpy(dtype=float)
        if len(values) < minimum_rows:
            raise ValueError(f"Need at least {minimum_rows} complete rows")
        if not np.isfinite(values).all():
            raise ValueError("Clean infinite values before clustering")
        scalers = {
            "standard": StandardScaler,
            "minmax": MinMaxScaler,
            "robust": RobustScaler,
        }
        if scaling not in scalers:
            raise ValueError("Choose standard, minmax, or robust scaling")
        scaler = scalers[scaling]()
        return retained, columns, scaler, scaler.fit_transform(values)

    @staticmethod
    def _cluster_metrics(values, labels):
        labels = np.asarray(labels)
        keep = labels != -1
        values, labels = values[keep], labels[keep]
        result = dict(silhouette=None, calinski_harabasz=None, davies_bouldin=None)
        if 1 < len(np.unique(labels)) < len(labels):
            result.update(
                calinski_harabasz=calinski_harabasz_score(values, labels),
                davies_bouldin=davies_bouldin_score(values, labels),
            )
            if len(labels) > 2000:
                rows = np.random.RandomState(42).permutation(len(labels))[:2000]
                values, labels = values[rows], labels[rows]
            if 1 < len(np.unique(labels)) < len(labels):
                result["silhouette"] = silhouette_score(values, labels)
        return result

    def find_optimal_clusters(self, columns: List[str] = None, max_k: int = 10,
                              *, scaling: str = "standard") -> Dict:
        """Evaluate K-Means across candidate cluster counts."""
        try:
            _, columns, _, values = self._clustering_data(columns, scaling, 10)
            if len(columns) < 2:
                raise ValueError("Need at least 2 numeric columns for clustering")
        except ValueError as error:
            return {"success": False, "message": str(error)}

        results = []
        for k in range(2, min(max_k + 1, len(values))):
            model = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = model.fit_predict(values)
            results.append({"k": k, "inertia": model.inertia_, **self._cluster_metrics(values, labels)})
        valid = [row for row in results if row["silhouette"] is not None]
        if not valid:
            return {"success": False, "message": "No candidate produced a valid silhouette score", "results": results}
        return {
            "success": True,
            "results": results,
            "optimal_k": max(valid, key=lambda row: row["silhouette"])["k"],
            "columns_used": columns,
            "scaling": scaling,
        }

    def _fit_cluster(self, model, columns, scaling, minimum_rows):
        try:
            frame, columns, scaler, values = self._clustering_data(columns, scaling, minimum_rows)
            labels = model.fit_predict(values)
        except ValueError as error:
            return {"success": False, "message": str(error)}

        frame["cluster"] = labels
        sizes = pd.Series(labels).value_counts().sort_index()
        result = {
            "success": True,
            "labels": labels.tolist(),
            "cluster_sizes": sizes.to_dict(),
            "n_clusters": int((sizes.index != -1).sum()),
            "n_noise": int(sizes.get(-1, 0)),
            "rows_used": len(frame),
            "rows_dropped": len(self.dl.df) - len(frame),
            "columns_used": columns,
            "scaling": scaling,
            "result_df": frame,
            **self._cluster_metrics(values, labels),
        }
        if isinstance(model, KMeans):
            centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=columns)
            result.update(inertia=model.inertia_, centers=centers.to_dict(orient="records"))
        if isinstance(model, GaussianMixture):
            probabilities = model.predict_proba(values)
            for i, probability in enumerate(probabilities.T):
                frame[f"cluster_{i}_prob"] = probability
            result.update(
                probabilities=probabilities.tolist(),
                means=scaler.inverse_transform(model.means_).tolist(),
                covariances=model.covariances_.tolist(),
            )
        return result

    def run_kmeans(self, columns: List[str] = None, n_clusters: int = 3,
                   *, scaling: str = "standard") -> Dict:
        """Run K-Means clustering."""
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        return self._fit_cluster(model, columns, scaling, n_clusters)

    def run_dbscan(self, columns: List[str] = None, eps: float = 0.5, min_samples: int = 5,
                   *, scaling: str = "standard") -> Dict:
        """Run DBSCAN clustering."""
        model = DBSCAN(eps=eps, min_samples=min_samples)
        return self._fit_cluster(model, columns, scaling, min_samples)

    def run_hierarchical(self, columns: List[str] = None, n_clusters: int = 3, linkage: str = "ward",
                         *, scaling: str = "standard") -> Dict:
        """Run Agglomerative Hierarchical Clustering."""
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
        return self._fit_cluster(model, columns, scaling, n_clusters)

    def run_gmm(self, columns: List[str] = None, n_components: int = 3,
                *, scaling: str = "standard") -> Dict:
        """Run Gaussian Mixture Model clustering."""
        model = GaussianMixture(n_components=n_components, random_state=42)
        return self._fit_cluster(model, columns, scaling, max(2, n_components))

    def compare_clustering(self, columns: List[str] = None, *, scaling: str = "standard",
                           n_clusters: Optional[int] = None, eps: float = 0.5,
                           min_samples: int = 5, linkage: str = "ward") -> Dict:
        """Compare all four clustering methods using the same features and scaling."""
        if n_clusters is None:
            optimal = self.find_optimal_clusters(columns, scaling=scaling)
            if not optimal["success"]:
                return optimal
            n_clusters = optimal["optimal_k"]
        runs = {
            "kmeans": self.run_kmeans(columns, n_clusters, scaling=scaling),
            "hierarchical": self.run_hierarchical(columns, n_clusters, linkage, scaling=scaling),
            "gmm": self.run_gmm(columns, n_clusters, scaling=scaling),
            "dbscan": self.run_dbscan(columns, eps, min_samples, scaling=scaling),
        }
        keys = (
            "silhouette", "calinski_harabasz", "davies_bouldin", "inertia",
            "cluster_sizes", "n_clusters", "n_noise", "rows_used", "rows_dropped",
        )
        return {
            "success": any(run["success"] for run in runs.values()),
            "optimal_k": n_clusters,
            "scaling": scaling,
            "comparison": {
                name: {key: run[key] for key in keys if key in run}
                for name, run in runs.items() if run["success"]
            },
            "errors": {name: run["message"] for name, run in runs.items() if not run["success"]},
        }

    # ==================== ANOMALY DETECTION ====================

    def detect_anomalies_isolation_forest(self, columns: List[str] = None, contamination: float = 0.1) -> Dict:
        """Detect anomalies using Isolation Forest."""
        self._require_data()

        if columns is None:
            columns = self.dl.df.select_dtypes(include=np.number).columns.tolist()

        data = self.dl.df[columns].dropna()
        if len(data) < 10:
            return {"success": False, "message": "Need at least 10 rows"}

        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        scores = iso_forest.fit_predict(data)
        anomaly_scores = iso_forest.decision_function(data)

        # -1 = anomaly, 1 = normal
        anomalies = scores == -1

        result_df = self.dl.df.loc[data.index].copy()
        result_df['is_anomaly'] = anomalies
        result_df['anomaly_score'] = anomaly_scores

        return {
            "success": True,
            "n_anomalies": int(anomalies.sum()),
            "anomaly_pct": float(anomalies.mean() * 100),
            "anomaly_indices": data.index[anomalies].tolist(),
            "result_df": result_df
        }

    def detect_anomalies_lof(self, columns: List[str] = None, n_neighbors: int = 20, contamination: float = 0.1) -> Dict:
        """Detect anomalies using Local Outlier Factor."""
        self._require_data()

        if columns is None:
            columns = self.dl.df.select_dtypes(include=np.number).columns.tolist()

        data = self.dl.df[columns].dropna()
        if len(data) < n_neighbors + 1:
            return {"success": False, "message": f"Need at least {n_neighbors + 1} rows"}

        lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination, novelty=False)
        scores = lof.fit_predict(data)
        anomaly_scores = -lof.negative_outlier_factor_  # Higher = more anomalous

        anomalies = scores == -1

        result_df = self.dl.df.loc[data.index].copy()
        result_df['is_anomaly'] = anomalies
        result_df['anomaly_score'] = anomaly_scores

        return {
            "success": True,
            "n_anomalies": int(anomalies.sum()),
            "anomaly_pct": float(anomalies.mean() * 100),
            "anomaly_indices": data.index[anomalies].tolist(),
            "result_df": result_df
        }

    def detect_anomalies_one_class_svm(self, columns: List[str] = None, nu: float = 0.1, kernel: str = 'rbf') -> Dict:
        """Detect anomalies using One-Class SVM."""
        self._require_data()

        if columns is None:
            columns = self.dl.df.select_dtypes(include=np.number).columns.tolist()

        data = self.dl.df[columns].dropna()
        if len(data) < 10:
            return {"success": False, "message": "Need at least 10 rows"}

        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)

        ocsvm = OneClassSVM(nu=nu, kernel=kernel, gamma='scale')
        scores = ocsvm.fit_predict(data_scaled)
        anomaly_scores = ocsvm.decision_function(data_scaled)

        anomalies = scores == -1

        result_df = self.dl.df.loc[data.index].copy()
        result_df['is_anomaly'] = anomalies
        result_df['anomaly_score'] = anomaly_scores

        return {
            "success": True,
            "n_anomalies": int(anomalies.sum()),
            "anomaly_pct": float(anomalies.mean() * 100),
            "anomaly_indices": data.index[anomalies].tolist(),
            "result_df": result_df
        }

    def detect_anomalies_zscore(self, columns: List[str] = None, threshold: float = 3.0) -> Dict:
        """Detect anomalies using Z-score method."""
        self._require_data()

        if columns is None:
            columns = self.dl.df.select_dtypes(include=np.number).columns.tolist()

        data = self.dl.df[columns].dropna()
        if len(data) < 10:
            return {"success": False, "message": "Need at least 10 rows"}

        # Constant columns carry no anomaly signal.
        spread = data.std(ddof=0).replace(0, np.nan)
        z_scores = ((data - data.mean()) / spread).abs().fillna(0).to_numpy()
        anomalies = (z_scores > threshold).any(axis=1)

        result_df = self.dl.df.loc[data.index].copy()
        result_df['is_anomaly'] = anomalies
        result_df['max_zscore'] = z_scores.max(axis=1)

        return {
            "success": True,
            "n_anomalies": int(anomalies.sum()),
            "anomaly_pct": float(anomalies.mean() * 100),
            "anomaly_indices": data.index[anomalies].tolist(),
            "result_df": result_df
        }

    def detect_anomalies_iqr(self, columns: List[str] = None, multiplier: float = 1.5) -> Dict:
        """Detect anomalies using IQR method."""
        self._require_data()

        if columns is None:
            columns = self.dl.df.select_dtypes(include=np.number).columns.tolist()

        data = self.dl.df[columns].dropna()
        if len(data) < 10:
            return {"success": False, "message": "Need at least 10 rows"}

        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - multiplier * IQR
        upper = Q3 + multiplier * IQR

        anomalies = ((data < lower) | (data > upper)).any(axis=1)

        result_df = self.dl.df.loc[data.index].copy()
        result_df['is_anomaly'] = anomalies

        return {
            "success": True,
            "n_anomalies": int(anomalies.sum()),
            "anomaly_pct": float(anomalies.mean() * 100),
            "anomaly_indices": data.index[anomalies].tolist(),
            "bounds": {"lower": lower.to_dict(), "upper": upper.to_dict()},
            "result_df": result_df
        }

    def compare_anomaly_methods(self, columns: List[str] = None) -> Dict:
        """Compare multiple anomaly detection methods."""
        self._require_data()

        if columns is None:
            columns = self.dl.df.select_dtypes(include=np.number).columns.tolist()

        methods = {
            "isolation_forest": lambda: self.detect_anomalies_isolation_forest(columns),
            "lof": lambda: self.detect_anomalies_lof(columns),
            "zscore": lambda: self.detect_anomalies_zscore(columns),
            "iqr": lambda: self.detect_anomalies_iqr(columns),
        }

        results = {}
        for name, method in methods.items():
            try:
                result = method()
                if result['success']:
                    results[name] = {
                        "n_anomalies": result['n_anomalies'],
                        "anomaly_pct": result['anomaly_pct'],
                        "anomaly_indices": set(result['anomaly_indices'])
                    }
            except Exception as e:
                results[name] = {"error": str(e)}

        # Find consensus anomalies (detected by multiple methods)
        all_indices = set()
        for r in results.values():
            if 'anomaly_indices' in r:
                all_indices.update(r['anomaly_indices'])

        consensus = {}
        for idx in all_indices:
            count = sum(1 for r in results.values() if 'anomaly_indices' in r and idx in r['anomaly_indices'])
            if count > 1:
                consensus[idx] = count

        return {
            "success": True,
            "methods": results,
            "consensus_anomalies": consensus,
            "n_consensus": len(consensus)
        }

    # ==================== VISUALIZATION HELPERS ====================

    def plot_clusters(self, result_df: pd.DataFrame, columns: List[str], cluster_col: str = 'cluster') -> str:
        """Create cluster visualization."""
        import plotly.express as px

        if len(columns) >= 2:
            fig = px.scatter(
                result_df, x=columns[0], y=columns[1], color=cluster_col,
                title=f"Clusters: {columns[0]} vs {columns[1]}"
            )
        elif len(columns) == 1:
            fig = px.histogram(
                result_df, x=columns[0], color=cluster_col,
                title=f"Cluster Distribution: {columns[0]}"
            )
        else:
            return None

        return fig.to_json()

    def plot_anomalies(self, result_df: pd.DataFrame, columns: List[str], anomaly_col: str = 'is_anomaly') -> str:
        """Create anomaly visualization."""
        import plotly.express as px

        if len(columns) >= 2:
            fig = px.scatter(
                result_df, x=columns[0], y=columns[1], color=anomaly_col,
                title=f"Anomalies: {columns[0]} vs {columns[1]}",
                color_discrete_map={True: 'red', False: 'blue'}
            )
        elif len(columns) == 1:
            fig = px.histogram(
                result_df, x=columns[0], color=anomaly_col,
                title=f"Anomaly Distribution: {columns[0]}",
                color_discrete_map={True: 'red', False: 'blue'}
            )
        else:
            return None

        return fig.to_json()

    def plot_time_series(self, column: str, decomposition: Dict = None) -> str:
        """Create time series visualization."""
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        if not isinstance(self.dl.df.index, pd.DatetimeIndex):
            return None

        if decomposition:
            fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                subplot_titles=['Observed', 'Trend', 'Seasonal', 'Residual'])

            for i, comp in enumerate(['observed', 'trend', 'seasonal', 'residual']):
                fig.add_trace(
                    go.Scatter(x=self.dl.df.index, y=decomposition[comp], name=comp.capitalize()),
                    row=i+1, col=1
                )
            fig.update_layout(height=800, title=f"Time Series Decomposition: {column}")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=self.dl.df.index, y=self.dl.df[column], name=column))
            fig.update_layout(title=f"Time Series: {column}")

        return fig.to_json()
