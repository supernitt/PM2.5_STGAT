"""Cross-validation: random 10-fold and site-based (leave-stations-out)."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
try:
    from sklearn.utils.parallel import Parallel, delayed
except ImportError:
    from joblib import Parallel, delayed
from sklearn.model_selection import KFold

from . import metrics

logger = logging.getLogger("pm25_stgat")


@dataclass
class FoldResult:
    fold: int
    y_true: np.ndarray
    y_pred: np.ndarray
    season: np.ndarray
    station_id: np.ndarray


def random_kfold_indices(n: int, n_splits: int = 10, seed: int = 42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(kf.split(np.arange(n)))


def site_kfold_indices(stations: np.ndarray, n_splits: int = 10, seed: int = 42):
    unique = np.array(sorted(np.unique(stations)))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    folds = np.array_split(unique, n_splits)
    splits = []
    for fold in folds:
        test_mask = np.isin(stations, fold)
        splits.append((np.where(~test_mask)[0], np.where(test_mask)[0]))
    return splits


def _run_fold(k: int, tr: np.ndarray, te: np.ndarray,
              df: pd.DataFrame,
              train_fn: Callable, predict_fn: Callable,
              target_col: str, model_name: str,
              n_folds: int = 0) -> FoldResult | None:
    import time as _time
    label = f"fold {k + 1}/{n_folds}" if n_folds else f"fold {k + 1}"
    logger.info("[%s] %s — train %d, test %d", model_name, label, len(tr), len(te))
    t0 = _time.time()
    train_df = df.iloc[tr].reset_index(drop=True)
    test_df  = df.iloc[te].reset_index(drop=True)
    try:
        model  = train_fn(train_df)
        y_pred = predict_fn(model, test_df)
    except Exception as e:
        logger.error("Fold %d failed for %s: %s", k, model_name, e)
        return None
    logger.info("[%s] %s done (%.1f min)", model_name, label, (_time.time() - t0) / 60)
    return FoldResult(
        fold=k,
        y_true=test_df[target_col].to_numpy(),
        y_pred=np.asarray(y_pred, dtype=float),
        season=test_df.get("season", pd.Series([None] * len(test_df))).to_numpy(),
        station_id=test_df.get("station_id", pd.Series([None] * len(test_df))).to_numpy(),
    )


def run_cv(df: pd.DataFrame,
           splits: list[tuple[np.ndarray, np.ndarray]],
           train_fn: Callable,
           predict_fn: Callable,
           target_col: str,
           scheme_name: str,
           model_name: str,
           n_jobs: int = 1,
           inverse_fn: Callable | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_folds = len(splits)
    logger.info("Starting %d-fold CV for %s (scheme: %s)", n_folds, model_name, scheme_name)
    raw = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_run_fold)(k, tr, te, df, train_fn, predict_fn,
                           target_col, model_name, n_folds)
        for k, (tr, te) in enumerate(splits)
    )
    fold_results: list[FoldResult] = [r for r in raw if r is not None]
    if not fold_results:
        empty = pd.DataFrame()
        return empty, empty, empty

    y_true_all  = np.concatenate([r.y_true    for r in fold_results])
    y_pred_all  = np.concatenate([r.y_pred    for r in fold_results])
    fold_ids    = np.concatenate([[r.fold] * len(r.y_true) for r in fold_results])
    season_all  = np.concatenate([r.season    for r in fold_results])
    sid_all     = np.concatenate([r.station_id for r in fold_results])

    mask = ~np.isnan(y_pred_all) & ~np.isnan(y_true_all)
    y_true_all = y_true_all[mask]
    y_pred_all = y_pred_all[mask]
    season_all = season_all[mask]
    sid_all    = sid_all[mask]
    fold_ids   = fold_ids[mask]

    # Inverse-transform to original scale (µg/m³) before computing metrics
    if inverse_fn is not None:
        y_true_m = inverse_fn(y_true_all)
        y_pred_m = np.clip(inverse_fn(y_pred_all), 0, None)
    else:
        y_true_m = y_true_all
        y_pred_m = y_pred_all

    cv_preds_df = pd.DataFrame({
        "model":      model_name,
        "scheme":     scheme_name,
        "fold":       fold_ids,
        "y_true":     y_true_m,
        "y_pred":     y_pred_m,
        "season":     season_all,
        "station_id": sid_all,
    })

    overall = {"model": model_name, "scheme": scheme_name,
               **metrics.all_metrics(y_true_m, y_pred_m)}

    strat_rows: list[dict] = []
    for season in pd.unique(season_all):
        if pd.isna(season):
            continue
        sm = season_all == season
        if sm.sum() < 5:
            continue
        strat_rows.append({
            "model": model_name, "scheme": scheme_name,
            "stratum": "season", "value": str(season),
            **metrics.all_metrics(y_true_m[sm], y_pred_m[sm]),
        })

    return pd.DataFrame([overall]), pd.DataFrame(strat_rows), cv_preds_df
