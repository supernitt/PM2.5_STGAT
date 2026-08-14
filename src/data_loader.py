"""Load and filter the station-day panel for northeastern Thailand."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("pm25_stgat")

SEASON_MAP = {
    12: "cool_dry", 1: "cool_dry", 2: "cool_dry",
    3: "hot_dry",   4: "hot_dry",  5: "hot_dry",
    6: "wet_monsoon", 7: "wet_monsoon", 8: "wet_monsoon",
    9: "wet_monsoon", 10: "wet_monsoon", 11: "wet_monsoon",
}


def _assemble_predictors(cols: dict) -> list[str]:
    preds: list[str] = []
    preds.append(cols["aod"])
    preds.extend(cols.get("tropomi", []))
    preds.extend(cols.get("meteo", []))
    preds.extend(cols.get("ancillary", []))
    return preds


def load_panel(panel_file: str,
               cols: dict,
               study_area: dict | None = None) -> pd.DataFrame:
    """Load the station-day panel and apply the northeastern Thailand spatial filter."""
    logger.info("Loading panel from %s", panel_file)
    df = pd.read_csv(panel_file, parse_dates=[cols["date"]])

    # Spatial filter — keep northeastern Thailand (Isan) stations.
    # The lat/lon box is a coarse pre-filter only: it is a rectangle, and
    # Isan's real shape is not, so the box also sweeps in several Central
    # Thailand provinces (Pathum Thani, Ayutthaya, Saraburi, Lopburi,
    # Nakhon Nayok) and one Lower-Northern province (Phetchabun). Those
    # station IDs are excluded explicitly below, verified against each
    # station's own province metadata in Air4Thai_station.csv.
    if study_area:
        lat_min = study_area.get("lat_min", -90)
        lat_max = study_area.get("lat_max",  90)
        lon_min = study_area.get("lon_min", -180)
        lon_max = study_area.get("lon_max",  180)
        before = len(df)
        df = df[
            df[cols["lat"]].between(lat_min, lat_max) &
            df[cols["lon"]].between(lon_min, lon_max)
        ].copy()
        logger.info("Spatial filter (lat %.1f–%.1f, lon %.1f–%.1f): "
                    "%d → %d rows, %d unique stations",
                    lat_min, lat_max, lon_min, lon_max,
                    before, len(df),
                    df[cols["station_id"]].nunique())

        exclude = set(study_area.get("exclude_stations", []))
        if exclude:
            before = len(df)
            before_stations = df[cols["station_id"]].nunique()
            df = df[~df[cols["station_id"]].isin(exclude)].copy()
            logger.info(
                "Non-Isan station exclusion (%d station IDs outside the lat/lon "
                "box's true provinces): %d → %d rows, %d → %d stations",
                len(exclude), before, len(df),
                before_stations, df[cols["station_id"]].nunique(),
            )

    df[cols["date"]] = pd.to_datetime(df[cols["date"]])
    df = df.sort_values([cols["date"], cols["station_id"]]).reset_index(drop=True)

    # Season label
    df["season"] = df[cols["date"]].dt.month.map(SEASON_MAP)

    # Cyclical month encoding (captures Jan–Dec seasonality continuously)
    _month = df[cols["date"]].dt.month
    df["month_sin"] = np.sin(2 * np.pi * _month / 12)
    df["month_cos"] = np.cos(2 * np.pi * _month / 12)

    # Cyclical day-of-year encoding (365-step resolution; resolves fire peak Feb–Mar)
    _doy = df[cols["date"]].dt.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * _doy / 365)
    df["doy_cos"] = np.cos(2 * np.pi * _doy / 365)

    # Wind direction (degrees FROM north, meteorological convention)
    u_col = cols.get("wind_u", "u10")
    v_col = cols.get("wind_v", "v10")
    if u_col in df.columns and v_col in df.columns:
        # atan2(-u, -v) gives the direction the wind is coming FROM (met. convention)
        # For graph edges we want direction the wind is going TO → atan2(u, v)
        df["wind_dir_to"] = np.degrees(np.arctan2(df[u_col], df[v_col])) % 360
    else:
        logger.warning("Wind component columns '%s'/'%s' not found — "
                       "graph edges will use distance-only weights.", u_col, v_col)
        df["wind_dir_to"] = np.nan

    logger.info("Panel loaded: %d rows, %d stations, %d dates",
                len(df), df[cols["station_id"]].nunique(),
                df[cols["date"]].nunique())
    return df


def assemble_predictors(cols: dict) -> list[str]:
    return _assemble_predictors(cols)
