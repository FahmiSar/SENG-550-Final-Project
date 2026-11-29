import time
import tracemalloc
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, SGDRegressor
from sklearn.metrics import (mean_absolute_error, r2_score, root_mean_squared_error)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


class PersistenceBaseline(BaseEstimator, RegressorMixin):
    def __init__(self, reference_col = "load_lag_24"):
        self.reference_col = reference_col
        
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[self.reference_col].to_numpy()


class LoadForecastingSuite:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.registry = self._init_models()
        self.trained = {}

    def _init_models(self):
        return {
            "Persistence_24h": PersistenceBaseline(reference_col="load_lag_24"),
            "Huber_Robust_Linear": Pipeline([
                ("scaler", RobustScaler()),
                ("reg", HuberRegressor(max_iter=200)),
            ]),
            "ElasticNet": Pipeline([
                ("scaler", StandardScaler()),
                ("reg", ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=self.seed)),
            ]),
            "SGD_Online_Regressor": Pipeline([
                ("scaler", StandardScaler()),
                (
                    "reg",
                    SGDRegressor(max_iter=1000, tol=1e-3, random_state=self.seed),
                ),
            ]),
            "Hist_Gradient_Boosting": HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=63,
                random_state=self.seed,
            ),
        }

    @staticmethod
    def _safe_smape(y_true, y_pred):
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        return float(np.mean(2.0 * np.abs(yt - yp) / (np.abs(yt) + np.abs(yp) + 1e-8)) * 100.0)

    def run_benchmarks(self, X_train, y_train, X_test, y_test):
        records = []

        for label, estimator in self.registry.items():
            print(f"Training {label}")
            tracemalloc.start()
            start_fit = time.perf_counter()
            estimator.fit(X_train, y_train)
            fit_duration = time.perf_counter() - start_fit
            _, peak_ram = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.trained[label] = estimator
            start_pred = time.perf_counter()
            y_hat = estimator.predict(X_test)
            pred_duration = time.perf_counter() - start_pred

            records.append({
                "model": label,
                "MAE": round(mean_absolute_error(y_test, y_hat), 4),
                "RMSE": round(root_mean_squared_error(y_test, y_hat), 4),
                "MAPE_pct": round(self._safe_smape(y_test, y_hat), 4),
                "R2": round(r2_score(y_test, y_hat), 4),
                "train_time_sec": round(fit_duration, 4),
                "infer_time_sec": round(pred_duration, 4),
                "peak_train_mem_mb": round(peak_ram / (1024 * 1024), 2)
            })

        return pd.DataFrame(records).sort_values("RMSE").reset_index(drop=True)

    def run_scaling_curve(self, X, y, model_names = None, ratios = (0.2, 0.4, 0.6, 0.8, 1.0),):
        targets = model_names or list(self.registry.keys())
        logs = []

        for name in targets:
            print(f"Scaling benchmark: {name}")
            for r in ratios:
                cutoff = int(len(X) * r)
                X_slice, y_slice = X.iloc[:cutoff], y.iloc[:cutoff]
                split = int(cutoff * 0.8)

                X_tr, X_te = X_slice.iloc[:split], X_slice.iloc[split:]
                y_tr, y_te = y_slice.iloc[:split], y_slice.iloc[split:]

                est = self._init_models()[name]

                tracemalloc.start()
                t0 = time.perf_counter()
                est.fit(X_tr, y_tr)
                t_fit = time.perf_counter() - t0
                _, mem_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                t1 = time.perf_counter()
                _ = est.predict(X_te)
                t_inf = time.perf_counter() - t1

                logs.append({
                    "model": name,
                    "data_fraction": r,
                    "total_rows": cutoff,
                    "train_time_sec": round(t_fit, 4),
                    "infer_time_sec": round(t_inf, 4),
                    "peak_mem_mb": round(mem_peak / (1024 * 1024), 2),
                })

        return pd.DataFrame(logs)

    def save_model(self, model_name, filepath):
        joblib.dump(self.trained[model_name], filepath)