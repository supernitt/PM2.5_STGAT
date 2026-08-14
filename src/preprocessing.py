"""Preprocessing: cleaning, gap-filling, smoothing, standardisation."""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("pm25_stgat")


# ------------------------------------------------------------------
def log_transform_target(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Apply log1p transform to the PM2.5 target column (clip negatives to 0 first)."""
    df = df.copy()
    df[target] = np.log1p(df[target].clip(lower=0))
    return df


def forward_fill_tropomi(df: pd.DataFrame,
                         tropomi_cols: list[str],
                         station_col: str,
                         date_col: str,
                         limit: int = 3) -> pd.DataFrame:
    """Forward-fill TROPOMI gaps (cloudy days) per station, up to *limit* days."""
    df = df.sort_values([station_col, date_col]).copy()
    for col in tropomi_cols:
        if col not in df.columns:
            continue
        df[col] = (df.groupby(station_col)[col]
                     .transform(lambda s: s.ffill(limit=limit)))
    return df


def smooth_predictors(df: pd.DataFrame,
                      predictors: list[str],
                      station_id: str,
                      date_col: str,
                      window_length: int = 11,
                      polyorder: int = 3,
                      static_predictors: list[str] | None = None) -> pd.DataFrame:
    """Apply Savitzky-Golay smoothing to temporal predictors per station."""
    static = set(static_predictors or [])
    df = df.sort_values([station_id, date_col]).copy()
    for col in predictors:
        if col in static or col not in df.columns:
            continue
        def _smooth_group(s: pd.Series) -> pd.Series:
            vals = s.to_numpy(dtype=float, copy=True)
            # Linear interpolate internal NaNs before smoothing
            idx = np.arange(len(vals))
            mask = np.isnan(vals)
            if mask.all():
                return s
            if mask.any():
                vals[mask] = np.interp(idx[mask], idx[~mask], vals[~mask])
            wl = min(window_length, len(vals))
            if wl % 2 == 0:
                wl -= 1
            if wl <= polyorder:
                return pd.Series(vals, index=s.index)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                smoothed = savgol_filter(vals, wl, polyorder)
            return pd.Series(smoothed, index=s.index)

        df[col] = df.groupby(station_id)[col].transform(_smooth_group)
    return df


def filter_missing(df: pd.DataFrame,
                   target: str,
                   aod: str,
                   drop_target: bool = True,
                   drop_aod: bool = False) -> pd.DataFrame:
    before = len(df)
    if drop_target:
        df = df.dropna(subset=[target])
    if drop_aod and aod in df.columns:
        df = df.dropna(subset=[aod])
    logger.info("filter_missing: %d → %d rows (dropped %d)", before, len(df), before - len(df))
    return df.reset_index(drop=True)


def drop_all_nan_predictors(df: pd.DataFrame, predictors: list[str]) -> list[str]:
    kept = [p for p in predictors if p in df.columns and not df[p].isna().all()]
    dropped = set(predictors) - set(kept)
    if dropped:
        logger.warning("Dropping all-NaN predictors: %s", sorted(dropped))
    return kept


def compute_vif(df: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X = df[predictors].dropna().to_numpy(dtype=float)
    if X.shape[0] < 2 or X.shape[1] < 2:
        return pd.DataFrame({"predictor": predictors, "VIF": [np.nan] * len(predictors)})
    rows = []
    for i, p in enumerate(predictors):
        try:
            v = variance_inflation_factor(X, i)
        except Exception:
            v = np.nan
        rows.append({"predictor": p, "VIF": round(v, 2)})
    return pd.DataFrame(rows)


def standardize(df: pd.DataFrame,
                predictors: list[str],
                scaler: StandardScaler | None = None,
                fit_on: pd.DataFrame | None = None) -> tuple[pd.DataFrame, StandardScaler]:
    df = df.copy()
    cols = [p for p in predictors if p in df.columns]
    fit_df = fit_on if fit_on is not None else df
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(fit_df[cols].fillna(0))
    df[cols] = scaler.transform(df[cols].fillna(0))
    return df, scaler
