import time
import tracemalloc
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
        """
        Initialises 5 models: Persistence_24h, Huber_Robust_Linear, ElasticNet, SGD_Online_Regressor,
        Hist_Gradient_Boosting. Appropriate scaling is applied where necessary.

        Retrurns:
            models (dict[str, PersistenceBaseline | Pipeline | HistGradientBoostingRegressor]):
                dictionary of models, set up with their pipelines.
        """
        models = {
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
                ("reg", SGDRegressor(max_iter=1000, tol=1e-3, random_state=self.seed)),
            ]),
            "Hist_Gradient_Boosting": HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=63,
                random_state=self.seed
            )
        }

        return models

    def memory_track(self, estimator, X, y):
        """
        Runs the actual benchmarking to measure time and memory use.

        Args:
            estimator (PersistenceBaseline | Pipeline | HistGradientBoostingRegressor): The model
                being tested.
            X (pd.DataFrame): Feature matrix
            y (pd.DataFrame): Target vector
        
        Returns:
            results (tuple(float, float)): Results of the benchmark test.
        """
        tracemalloc.start()
        start = time.perf_counter()
        estimator.fit(X, y)
        run_time = time.perf_counter() - start
        _, mem_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        results = (mem_peak, run_time)
        return results


    def run_benchmarks(self, X_train, y_train, X_test, y_test):
        """
        Runs benchmark tests, specifically model accuracy (MAE, RMSE, R2), latency tests (train time
        and infer time), and memory use tests (peak train memory use in MB)

        Args:
            X_train (pd.DataFrame): Feature matrix for training
            y_train (pd.DataFrame): Target vector for training
            X_test (pd.DataFrame): Feature matrix for testing
            y_test (pd.DataFrame): Target vector for testing
        
        Returns:
            test_results (pd.DataFrame): Results of the model accuracy test, latency test, 
                and memory use test.
        """
        records = []

        for label, estimator in self.registry.items():
            print(f"Training {label}")

            peak_ram, fit_duration = self.memory_track(estimator, X_train, y_train)
            self.trained[label] = estimator
            start_pred = time.perf_counter()
            y_hat = estimator.predict(X_test)
            pred_duration = time.perf_counter() - start_pred

            records.append({
                "model": label,
                "MAE": round(mean_absolute_error(y_test, y_hat), 4),
                "RMSE": round(root_mean_squared_error(y_test, y_hat), 4),
                "R2": round(r2_score(y_test, y_hat), 4),
                "train_time_sec": round(fit_duration, 4),
                "infer_time_sec": round(pred_duration, 4),
                "peak_train_mem_mb": round(peak_ram / (1024 * 1024), 2)
            })

        test_results = pd.DataFrame(records).sort_values("RMSE").reset_index(drop=True)
        return test_results

    def run_scaling_curve(self, X, y, model_names = None, ratios = [0.2, 0.4, 0.6, 0.8, 1.0]):
        """
        Runs the memory use test, but for various dataset sizes.

        Args:
            X (pd.DataFrame): Feature matrix
            y (pd.DataFrame): Target vector
            model_names (list[str] | None): List of all the names of models. Defaults to None.
            ratios (list(float)): List of percentages of dataset being used. Defaults to
                [0.2, 0.4, 0.6, 0.8, 1.0]

        Returns:
            results (pd.DataFrame): Results of the tests run.
        """
        targets = model_names or list(self.registry.keys())
        logs = []

        for name in targets:
            print(f"Scaling benchmark: {name}")
            for r in ratios:
                cutoff = int(len(X) * r)
                X_slice, y_slice = X.iloc[:cutoff], y.iloc[:cutoff]
                split = int(cutoff * 0.8)
                X_train, X_test = X_slice.iloc[:split], X_slice.iloc[split:]
                y_train, y_test = y_slice.iloc[:split], y_slice.iloc[split:]

                estimator = self._init_models()[name]
                mem_peak, fit_duration = self.memory_track(estimator, X_train, y_train)

                t1 = time.perf_counter()
                _ = estimator.predict(X_test)
                t_inf = time.perf_counter() - t1

                logs.append({
                    "model": name,
                    "data_fraction": r,
                    "total_rows": cutoff,
                    "train_time_sec": round(fit_duration, 4),
                    "infer_time_sec": round(t_inf, 4),
                    "peak_mem_mb": round(mem_peak / (1024 * 1024), 2),
                })

        results = pd.DataFrame(logs)
        return results