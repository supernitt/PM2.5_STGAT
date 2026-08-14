"""Two-stage STGAT-GWR hybrid model.

Stage 1 : STGATModel  — captures spatiotemporal PM2.5 patterns via
           a graph attention network with GRU temporal encoder.
Stage 2 : GWRStage2   — fits daily GWR on STGAT residuals to absorb
           residual spatial autocorrelation left by the global DL model.

The interface mirrors the luktarn HybridTreeGWR so the same CV harness works.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .stgat_model import STGATModel
from .gwr_model import GWRStage2, GWRStage2Output

logger = logging.getLogger("pm25_stgat")


class HybridSTGATGWR:
    """STGAT (Stage 1) + GWR residual correction (Stage 2)."""

    def __init__(self,
                 stgat: STGATModel,
                 gwr: GWRStage2,
                 target: str,
                 predictors: list[str],
                 station_id: str,
                 date_col: str):
        self.stgat       = stgat
        self.gwr         = gwr
        self.target      = target
        self.predictors  = list(predictors)
        self.station_id  = station_id
        self.date_col    = date_col
        self.gwr_output_: GWRStage2Output | None = None

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "HybridSTGATGWR":
        logger.info("Stage 1 — fitting ST-GAT on %d rows / %d stations / %d dates",
                    len(df), df[self.station_id].nunique(),
                    df[self.date_col].nunique())
        self.stgat.fit(df)

        # Compute Stage-1 residuals on the training set
        y_hat = self.stgat.predict(df)
        df2   = df.copy()
        df2["stgat_residual"] = df[self.target].to_numpy() - y_hat

        valid = ~np.isnan(y_hat)
        n_valid = valid.sum()
        logger.info("Stage 1 done — %d/%d training rows have a valid prediction",
                    n_valid, len(df))

        if n_valid < len(df):
            logger.warning("%d rows have NaN Stage-1 prediction — they will "
                           "be excluded from Stage-2 GWR fitting.", len(df) - n_valid)
        df2 = df2[valid].reset_index(drop=True)

        logger.info("Stage 2 — fitting GWR on Stage-1 residuals")
        self.gwr_output_ = self.gwr.fit_all(df2, residual_col="stgat_residual")
        return self

    # ------------------------------------------------------------------
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict PM2.5 for all rows in df."""
        y_hat  = self.stgat.predict(df)
        result = y_hat.copy()

        if self.gwr_output_ is None:
            return result

        # Out-of-sample GWR extrapolation — works for stations the GWR stage
        # never saw during fitting (e.g. held-out CV stations), unlike a
        # same-station lookup against the fitted correction map.
        result += self.gwr.predict_all(self.gwr_output_, df, self.date_col)
        return result
