"""Merge per-predictor GEE CSVs into the final station-day panel.

Derives:
  rh  = relative humidity from t2m + d2m (August–Roche–Magnus approximation)
  ws  = wind speed from u10 + v10
  t2m = already in °C from gee_extract_stations.py

Forward-fills TROPOMI gaps (cloud contamination) up to 3 days per station.
Linearly interpolates NDVI from 16-day to daily per station.

Usage
-----
    python scripts/merge_gee_exports.py \
        --gee-dir  data/gee_exports \
        --pm25-file data/pcd_pm25_daily.csv \
        --out       data/panel.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PREDICTORS_DAILY = [
    "aod", "no2", "so2", "o3", "co", "hcho",
    "t2m", "d2m", "u10", "v10", "prec", "ssr", "sp", "blh",
    "frp", "ndvi",
]
PREDICTORS_STATIC = ["elev", "pop"]


def _load_predictor(gee_dir: Path, name: str) -> pd.DataFrame | None:
    """Load and concatenate all chunk CSVs for one predictor."""
    files = sorted(gee_dir.glob(f"pcd_{name}*.csv"))
    if not files:
        print(f"  [WARN] No files for predictor '{name}'")
        return None
    chunks = [pd.read_csv(f) for f in files]
    df = pd.concat(chunks, ignore_index=True)
    # Composite products (e.g. NDVI/MOD13A2) are exported with a
    # date_start/date_end window instead of a single 'date' column. Use the
    # window start as the representative date so this merges on
    # ['station_id', 'date'] like every other predictor below, instead of
    # falling back to a station_id-only merge that cross-joins every
    # composite value onto every day for that station.
    if "date" not in df.columns and "date_start" in df.columns:
        df["date"] = df["date_start"]
    # Keep only the columns we need
    cols = ["station_id", "date", name] if "date" in df.columns else ["station_id", name]
    df = df[[c for c in cols if c in df.columns]].copy()
    return df


def _rh_from_t_d(t_c: pd.Series, d_c: pd.Series) -> pd.Series:
    """Relative humidity (%) from 2-m temperature and dewpoint (°C)."""
    e_t = 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))
    e_d = 6.112 * np.exp(17.67 * d_c / (d_c + 243.5))
    return (e_d / e_t * 100).clip(0, 100)


def _interpolate_ndvi(df: pd.DataFrame) -> pd.DataFrame:
    """Linearly interpolate NDVI from 16-day composites to daily per station."""
    if "ndvi" not in df.columns:
        return df
    df = df.sort_values(["station_id", "date"]).copy()
    df["ndvi"] = (df.groupby("station_id")["ndvi"]
                    .transform(lambda s: s.interpolate(method="linear",
                                                        limit_direction="both")))
    return df


def _forward_fill_tropomi(df: pd.DataFrame, limit: int = 3) -> pd.DataFrame:
    """Forward-fill TROPOMI columns within each station (cloud gaps)."""
    tropomi = [c for c in ["no2", "so2", "o3", "co", "hcho"] if c in df.columns]
    df = df.sort_values(["station_id", "date"]).copy()
    for col in tropomi:
        df[col] = df.groupby("station_id")[col].transform(
            lambda s: s.ffill(limit=limit))
    return df


def parse_args():
    p = argparse.ArgumentParser(description="Merge GEE exports → panel.csv")
    p.add_argument("--gee-dir",   required=True)
    p.add_argument("--pm25-file", required=True)
    p.add_argument("--out",       default="data/panel.csv")
    return p.parse_args()


def main():
    args  = parse_args()
    gee   = Path(args.gee_dir)
    pm_df = pd.read_csv(args.pm25_file, parse_dates=["date"])
    print(f"PM2.5 records: {len(pm_df):,} rows, "
          f"{pm_df['station_id'].nunique()} stations")

    panel = pm_df.copy()

    # Merge daily predictors
    for name in PREDICTORS_DAILY:
        pred_df = _load_predictor(gee, name)
        if pred_df is None:
            continue
        if "date" in pred_df.columns:
            pred_df["date"] = pd.to_datetime(pred_df["date"])
            panel = panel.merge(pred_df, on=["station_id", "date"], how="left")
        else:
            panel = panel.merge(pred_df, on="station_id", how="left")
        print(f"  merged {name}: {pred_df.shape}")

    # Merge static predictors, and record which stations GEE was ever
    # queried for (elev/pop are 1-row-per-station, so their station_id set
    # is the ground truth for "has satellite coverage" regardless of how
    # many daily predictor values later turn out missing to cloud cover).
    covered_stations: set[str] = set()
    for name in PREDICTORS_STATIC:
        pred_df = _load_predictor(gee, name)
        if pred_df is None:
            continue
        if "date" in pred_df.columns:
            pred_df = pred_df.drop(columns=["date"])
        pred_df = pred_df.drop_duplicates("station_id")
        covered_stations |= set(pred_df["station_id"])
        panel = panel.merge(pred_df, on="station_id", how="left")
        print(f"  merged {name} (static): {pred_df.shape}")

    # Derived meteorological variables
    if "t2m" in panel.columns and "d2m" in panel.columns:
        panel["rh"] = _rh_from_t_d(panel["t2m"], panel["d2m"])
        print("  derived rh from t2m + d2m")
    if "u10" in panel.columns and "v10" in panel.columns:
        panel["ws"] = np.sqrt(panel["u10"] ** 2 + panel["v10"] ** 2)
        print("  derived ws from u10 + v10")

    # NDVI daily interpolation
    panel = _interpolate_ndvi(panel)
    print("  NDVI interpolated to daily")

    # TROPOMI forward-fill (cloud gaps)
    panel = _forward_fill_tropomi(panel)
    print("  TROPOMI forward-filled (limit=3 days)")

    # Wind direction (degrees toward which wind blows)
    if "u10" in panel.columns and "v10" in panel.columns:
        panel["wind_dir_to"] = (
            np.degrees(np.arctan2(panel["u10"], panel["v10"])) % 360
        )

    panel = panel.sort_values(["station_id", "date"]).reset_index(drop=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out, index=False)
    print(f"\nPanel saved → {out}")
    print(f"  Shape: {panel.shape}")
    print(f"  Columns: {list(panel.columns)}")
    print(f"  Missing PM2.5: {panel['pm25'].isna().sum():,}")

    n_stations = panel["station_id"].nunique()
    n_covered = len(covered_stations)
    print(f"  Stations with GEE coverage: {n_covered} / {n_stations} "
          f"(the rest fall outside the study-area bounding box and are "
          f"expected to be dropped by data_loader.load_panel() before training)")

    if "aod" in panel.columns:
        in_scope = panel["station_id"].isin(covered_stations)
        out_scope = ~in_scope
        print(f"  Missing AOD, all rows        : {panel['aod'].isna().sum():,} / {len(panel):,}")
        print(f"  Missing AOD, out-of-scope    : {panel.loc[out_scope, 'aod'].isna().sum():,} "
              f"/ {out_scope.sum():,} (100% expected — never queried via GEE)")
        print(f"  Missing AOD, in-scope stations: {panel.loc[in_scope, 'aod'].isna().sum():,} "
              f"/ {in_scope.sum():,} (cloud-masked MAIAC retrievals — expected, "
              f"handled by preprocessing.smooth_predictors)")


if __name__ == "__main__":
    main()
