"""Benchmark models: XGBoost, XGBoost-GWR, TabNet, TabNet-GWR.

All expose a scikit-learn–style fit(X, y) / predict(X) interface
so the same CV harness works for every model.
"""
from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
try:
    from sklearn.utils.parallel import Parallel, delayed
except ImportError:          # sklearn < 1.1
    from joblib import Parallel, delayed
from sklearn.model_selection import KFold

logger = logging.getLogger("pm25_stgat")


# ======================================================================
# XGBoost (standalone)
# ======================================================================
class XGBModel:
    def __init__(self, n_estimators: int = 500, max_depth: int = 6,
                 learning_rate: float = 0.05, subsample: float = 0.8,
                 colsample_bytree: float = 0.8, seed: int = 42,
                 n_jobs: int = -1):
        # n_jobs default (-1, all threads) is right for a single standalone
        # fit. When several XGBModel instances train concurrently (e.g. one
        # per CV fold under an outer joblib Parallel), pass a smaller value
        # here so the outer and inner parallelism don't both claim every
        # thread at once.
        self.params = dict(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=subsample,
            colsample_bytree=colsample_bytree, random_state=seed,
            tree_method="hist", n_jobs=n_jobs,
        )
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBModel":
        from xgboost import XGBRegressor
        self.model = XGBRegressor(**self.params)
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


def tune_xgb(X: np.ndarray, y: np.ndarray, grid: dict,
             n_splits: int = 5, seed: int = 42,
             n_jobs: int = -1) -> dict:
    from xgboost import XGBRegressor
    from sklearn.model_selection import GridSearchCV
    base = XGBRegressor(tree_method="hist", n_jobs=1, random_state=seed)
    gs   = GridSearchCV(base, grid, cv=KFold(n_splits, shuffle=True, random_state=seed),
                        scoring="neg_root_mean_squared_error",
                        n_jobs=n_jobs, refit=False)
    gs.fit(X, y)
    best = gs.best_params_
    logger.info("XGB best params: %s", best)
    return best


# ======================================================================
# TabNet (standalone)
# ======================================================================
class TabNetModel:
    """pytorch-tabnet wrapper with simple fit/predict interface."""

    def __init__(self, n_d: int = 32, n_steps: int = 5,
                 gamma: float = 1.3, epochs: int = 150,
                 patience: int = 20, batch_size: int = 1024,
                 seed: int = 42):
        self.n_d        = n_d
        self.n_steps    = n_steps
        self.gamma      = gamma
        self.epochs     = epochs
        self.patience   = patience
        self.batch_size = batch_size
        self.seed       = seed
        self.model      = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabNetModel":
        from pytorch_tabnet.tab_model import TabNetRegressor
        self.model = TabNetRegressor(
            n_d=self.n_d, n_a=self.n_d, n_steps=self.n_steps,
            gamma=self.gamma, seed=self.seed, verbose=0,
        )
        # TabNet expects y as (n, 1)
        self.model.fit(
            X.astype(np.float32), y.reshape(-1, 1).astype(np.float32),
            max_epochs=self.epochs,
            patience=self.patience,
            batch_size=self.batch_size,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X.astype(np.float32)).flatten()


def _eval_tabnet_combo(n_d: int, n_steps: int, gamma: float,
                       X: np.ndarray, y: np.ndarray,
                       n_splits: int, seed: int, grid: dict) -> tuple[dict, float]:
    """Fit+score one (n_d, n_steps, gamma) combo over its k folds. Runs as
    a standalone unit of work so tune_tabnet can parallelise across combos
    instead of training every fold of every combo serially."""
    from pytorch_tabnet.tab_model import TabNetRegressor
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rmses = []
    for tr, te in kf.split(X):
        m = TabNetRegressor(n_d=n_d, n_a=n_d, n_steps=n_steps,
                            gamma=gamma, seed=seed, verbose=0)
        m.fit(
            X[tr].astype(np.float32),
            y[tr].reshape(-1, 1).astype(np.float32),
            max_epochs=grid.get("epochs", 100),
            patience=grid.get("patience", 15),
            batch_size=grid.get("batch_size", 1024),
        )
        p = m.predict(X[te].astype(np.float32)).flatten()
        rmses.append(float(np.sqrt(np.mean((y[te] - p) ** 2))))
    mean_rmse = float(np.mean(rmses))
    params = {"n_d": n_d, "n_steps": n_steps, "gamma": gamma}
    logger.info("TabNet n_d=%d n_steps=%d gamma=%.2f → rmse=%.4f",
                n_d, n_steps, gamma, mean_rmse)
    return params, mean_rmse


def tune_tabnet(X: np.ndarray, y: np.ndarray, grid: dict,
                n_splits: int = 3, seed: int = 42,
                n_jobs: int = 1) -> dict:
    """Grid search for TabNet, parallelised across (n_d, n_steps, gamma)
    combos.

    n_jobs controls how many combos train concurrently. Each combo spins up
    its own CUDA context (TabNet defaults to GPU when available), so this
    should stay small relative to GPU memory (a handful of concurrent
    TabNet models, not the full CPU thread count) — pass a conservative
    value such as configs' compute.gpu_parallel_jobs, not the CPU n_jobs.
    """
    n_d_list     = grid.get("n_d", [32])
    n_steps_list = grid.get("n_steps", [5])
    gamma_list   = grid.get("gamma", [1.3])
    combos = list(itertools.product(n_d_list, n_steps_list, gamma_list))

    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_eval_tabnet_combo)(n_d, n_steps, gamma, X, y, n_splits, seed, grid)
        for n_d, n_steps, gamma in combos
    )

    best_params, best_rmse = min(results, key=lambda r: r[1])
    logger.info("TabNet best params: %s (rmse=%.4f)", best_params, best_rmse)
    return best_params


# ======================================================================
# Hybrid XGBoost-GWR (from luktarn — used as benchmark)
# ======================================================================
class HybridXGBGWR:
    """XGBoost Stage-1 + GWR Stage-2 residual correction (luktarn benchmark)."""

    def __init__(self, xgb_params: dict,
                 gwr,            # GWRStage2 instance
                 target: str,
                 predictors: list[str],
                 station_id: str,
                 date_col: str):
        from .benchmarks import XGBModel
        self.xgb        = XGBModel(**xgb_params)
        self.gwr        = gwr
        self.target     = target
        self.predictors = list(predictors)
        self.station_id = station_id
        self.date_col   = date_col
        self.gwr_output_ = None

    def fit(self, df: pd.DataFrame) -> "HybridXGBGWR":
        X = df[self.predictors].to_numpy()
        y = df[self.target].to_numpy()
        self.xgb.fit(X, y)
        df2 = df.copy()
        df2["xgb_residual"] = y - self.xgb.predict(X)
        self.gwr_output_ = self.gwr.fit_all(df2, residual_col="xgb_residual")
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        y_hat  = self.xgb.predict(df[self.predictors].to_numpy())
        result = y_hat.copy()
        if self.gwr_output_ is None:
            return result
        result += self.gwr.predict_all(self.gwr_output_, df, self.date_col)
        return result


# ======================================================================
# Hybrid TabNet-GWR
# ======================================================================
class HybridTabNetGWR:
    """TabNet Stage-1 + GWR Stage-2 residual correction."""

    def __init__(self, tabnet_params: dict, gwr,
                 target: str, predictors: list[str],
                 station_id: str, date_col: str):
        self.tabnet     = TabNetModel(**tabnet_params)
        self.gwr        = gwr
        self.target     = target
        self.predictors = list(predictors)
        self.station_id = station_id
        self.date_col   = date_col
        self.gwr_output_ = None

    def fit(self, df: pd.DataFrame) -> "HybridTabNetGWR":
        X = df[self.predictors].to_numpy()
        y = df[self.target].to_numpy()
        self.tabnet.fit(X, y)
        df2 = df.copy()
        df2["tabnet_residual"] = y - self.tabnet.predict(X)
        self.gwr_output_ = self.gwr.fit_all(df2, residual_col="tabnet_residual")
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        y_hat  = self.tabnet.predict(df[self.predictors].to_numpy())
        result = y_hat.copy()
        if self.gwr_output_ is None:
            return result
        result += self.gwr.predict_all(self.gwr_output_, df, self.date_col)
        return result
