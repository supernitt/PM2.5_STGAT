"""Extract predictors at PCD station locations via Google Earth Engine.

Predictor set (northeastern Thailand, 2023-01-01 → 2025-12-31):
  Satellite aerosol : MAIAC AOD (MCD19A2)
  TROPOMI gases     : NO2, SO2, O3, CO, HCHO  (Sentinel-5P OFFL L3)
  ERA5-Land met     : t2m, d2m, u10, v10, prec, ssr, sp  (daily)
  ERA5 BLH          : blh (hourly → daily mean)
  VIIRS fire        : frp (VNP14A1, daily sum in 1-km buffer)
  MODIS NDVI        : MOD13A2 (16-day, interpolated later)
  SRTM elevation    : static
  GPWv4 population  : static

Usage
-----
    python scripts/gee_extract_stations.py \
        --stations data/Air4Thai_station.csv \
        --out      data/gee_exports \
        --start    2023-01-01 \
        --end      2025-12-31

Requires an authenticated Earth Engine account:
    earthengine authenticate
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd


# ── GEE product specs ─────────────────────────────────────────────────
PRODUCTS = {
    # ── MAIAC AOD ──────────────────────────────────────────────────────
    "aod": {
        "collection": "MODIS/061/MCD19A2_GRANULES",
        "band":       "Optical_Depth_047",
        "scale":      0.001,
        "mask_band":  "QA_best",
        "mask_val":   0,              # keep QA == 0 (best quality)
        "reducer":    "mean",
        "buffer_m":   1000,
        "temporal":   "daily",
    },
    # ── TROPOMI NO2 ────────────────────────────────────────────────────
    "no2": {
        "collection": "COPERNICUS/S5P/OFFL/L3_NO2",
        "band":       "tropospheric_NO2_column_number_density",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   3500,           # TROPOMI pixel ~3.5 × 5.5 km
        "temporal":   "daily",
    },
    # ── TROPOMI SO2 ────────────────────────────────────────────────────
    "so2": {
        "collection": "COPERNICUS/S5P/OFFL/L3_SO2",
        "band":       "SO2_column_number_density",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   3500,
        "temporal":   "daily",
    },
    # ── TROPOMI O3 ─────────────────────────────────────────────────────
    "o3": {
        "collection": "COPERNICUS/S5P/OFFL/L3_O3",
        "band":       "O3_column_number_density",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   3500,
        "temporal":   "daily",
    },
    # ── TROPOMI CO ─────────────────────────────────────────────────────
    "co": {
        "collection": "COPERNICUS/S5P/OFFL/L3_CO",
        "band":       "CO_column_number_density",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   3500,
        "temporal":   "daily",
    },
    # ── TROPOMI HCHO ───────────────────────────────────────────────────
    "hcho": {
        "collection": "COPERNICUS/S5P/OFFL/L3_HCHO",
        "band":       "tropospheric_HCHO_column_number_density",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   3500,
        "temporal":   "daily",
    },
    # ── ERA5-Land (daily aggregates) ───────────────────────────────────
    "t2m": {
        "collection": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "band":       "temperature_2m",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   5500,
        "temporal":   "daily",
        "convert":    lambda x: x - 273.15,   # K → °C
    },
    "d2m": {
        "collection": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "band":       "dewpoint_temperature_2m",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   5500,
        "temporal":   "daily",
        "convert":    lambda x: x - 273.15,
    },
    "u10": {
        "collection": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "band":       "u_component_of_wind_10m",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   5500,
        "temporal":   "daily",
    },
    "v10": {
        "collection": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "band":       "v_component_of_wind_10m",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   5500,
        "temporal":   "daily",
    },
    "prec": {
        "collection": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "band":       "total_precipitation_sum",
        "scale":      1000.0,         # m → mm
        "reducer":    "sum",
        "buffer_m":   5500,
        "temporal":   "daily",
    },
    "ssr": {
        "collection": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "band":       "surface_solar_radiation_downwards_sum",
        "scale":      1e-6,           # J → MJ
        "reducer":    "sum",
        "buffer_m":   5500,
        "temporal":   "daily",
    },
    "sp": {
        "collection": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "band":       "surface_pressure",
        "scale":      0.01,           # Pa → hPa
        "reducer":    "mean",
        "buffer_m":   5500,
        "temporal":   "daily",
    },
    # ── ERA5 BLH (hourly, averaged to daily) ───────────────────────────
    "blh": {
        "collection": "ECMWF/ERA5/HOURLY",
        "band":       "boundary_layer_height",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   14000,          # ERA5 ~27 km
        "temporal":   "daily_from_hourly",
    },
    # ── VIIRS fire radiative power ──────────────────────────────────────
    "frp": {
        "collection": "NASA/VIIRS/002/VNP14A1",
        "band":       "MaxFRP",
        "scale":      0.1,
        "reducer":    "sum",
        "buffer_m":   1000,
        "temporal":   "daily",
        "fill_zero":  True,           # no-fire days → 0
    },
    # ── MODIS NDVI (16-day) ─────────────────────────────────────────────
    "ndvi": {
        "collection": "MODIS/061/MOD13A2",
        "band":       "NDVI",
        "scale":      0.0001,
        "reducer":    "mean",
        "buffer_m":   500,
        "temporal":   "16day",
    },
    # ── SRTM elevation (static) ─────────────────────────────────────────
    "elev": {
        "collection": "USGS/SRTMGL1_003",
        "band":       "elevation",
        "scale":      1.0,
        "reducer":    "mean",
        "buffer_m":   500,
        "temporal":   "static",
    },
    # ── GPWv4 population density (static ImageCollection — pick 2020 epoch) ──
    "pop": {
        "collection":  "CIESIN/GPWv411/GPW_Population_Density",
        "band":        "population_density",
        "filter_date": "2020-01-01",   # GPWv4 epochs: 2000,2005,2010,2015,2020
        "scale":       1.0,
        "reducer":     "mean",
        "buffer_m":    500,
        "temporal":    "static",
    },
}

# Northeastern Thailand (Isan) bounding box for GEE filtering [lon_min, lat_min, lon_max, lat_max]
NE_TH_BBOX = [100.5, 14.0, 106.0, 18.5]


def parse_args():
    p = argparse.ArgumentParser(description="Extract GEE predictors at PCD stations")
    p.add_argument("--stations", required=True,
                   help="CSV with station_id, lat, lon")
    p.add_argument("--out", default="data/gee_exports",
                   help="Output directory for per-predictor CSVs")
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--end",   default="2025-12-31")
    p.add_argument("--predictors", default="all",
                   help="Comma-separated predictor names, or 'all'")
    p.add_argument("--chunk-months", type=int, default=3,
                   help="Months per GEE task chunk (reduce if quota exceeded)")
    return p.parse_args()


def _monthly_chunks(start: str, end: str, chunk_months: int):
    """Yield (chunk_start, chunk_end) date strings covering [start, end]."""
    cur = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    while cur <= end_ts:
        nxt = cur + pd.DateOffset(months=chunk_months)
        yield cur.strftime("%Y-%m-%d"), min(nxt, end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        cur = nxt


def extract_predictor(ee, predictor: str, spec: dict,
                      stations_fc, start: str, end: str,
                      out_path: Path) -> bool:
    """Extract one predictor for [start, end] and save to out_path CSV.

    Returns True if successful, False if skipped (file exists or error).
    Output schema:
      - daily / daily_from_hourly : station_id, date, <predictor>   (one row per station-day)
      - 16day / static            : station_id, date_start, date_end, <predictor>
    """
    if out_path.exists():
        print(f"  [SKIP] {out_path.name} already exists")
        return True

    try:
        rows = []

        # ── Static (elevation, population) ──────────────────────────────
        if spec["temporal"] == "static":
            if "filter_date" in spec:
                # ImageCollection with discrete epochs (e.g. GPWv4)
                epoch_end = (pd.Timestamp(spec["filter_date"])
                             + pd.DateOffset(years=1)).strftime("%Y-%m-%d")
                img = (ee.ImageCollection(spec["collection"])
                       .filterDate(spec["filter_date"], epoch_end)
                       .first()
                       .select(spec["band"])
                       .multiply(spec["scale"]))
            else:
                img = ee.Image(spec["collection"]).select(spec["band"]).multiply(spec["scale"])
            sampled = img.reduceRegions(
                collection=stations_fc,
                reducer=ee.Reducer.mean(),
                scale=spec["buffer_m"],
            )
            for feat in sampled.getInfo()["features"]:
                props = feat["properties"]
                rows.append({"station_id": props.get("station_id"),
                             predictor:    props.get("mean")})

        # ── Daily products (TROPOMI, ERA5-Land met, ERA5 BLH) ───────────
        elif spec["temporal"] in ("daily", "daily_from_hourly"):
            # Python day-by-day loop: composite all images for each day (.mean()),
            # then sample 28 stations → 28 features per call, well under the
            # 5000-element getInfo() limit.
            # (Server-side map over the raw collection fails for TROPOMI because
            #  L3 stores ~14 per-orbit swaths per day → ~35k features per chunk.)
            base_coll = (ee.ImageCollection(spec["collection"])
                         .filterDate(start, end)
                         .select(spec["band"]))
            for dt in pd.date_range(start,
                                    pd.Timestamp(end) - pd.Timedelta(days=1),
                                    freq="D"):
                d0 = dt.strftime("%Y-%m-%d")
                d1 = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                try:
                    if spec.get("reducer") == "sum":
                        img = base_coll.filterDate(d0, d1).sum().multiply(spec["scale"])
                    else:
                        img = base_coll.filterDate(d0, d1).mean().multiply(spec["scale"])
                    sampled = img.reduceRegions(
                        collection=stations_fc,
                        reducer=ee.Reducer.mean(),
                        scale=spec["buffer_m"],
                    )
                    for feat in sampled.getInfo()["features"]:
                        props = feat["properties"]
                        rows.append({"station_id": props.get("station_id"),
                                     "date":       d0,
                                     predictor:    props.get("mean")})
                except Exception as day_err:
                    print(f"    [WARN] {d0} skipped: {day_err}")

        # ── 16-day / other composites (NDVI) ────────────────────────────
        else:
            coll = (ee.ImageCollection(spec["collection"])
                    .filterDate(start, end)
                    .select(spec["band"]))
            img = (coll.mean() if spec.get("reducer") != "sum" else coll.sum())
            img = img.multiply(spec["scale"])
            sampled = img.reduceRegions(
                collection=stations_fc,
                reducer=ee.Reducer.mean(),
                scale=spec["buffer_m"],
            )
            for feat in sampled.getInfo()["features"]:
                props = feat["properties"]
                rows.append({"station_id": props.get("station_id"),
                             "date_start": start,
                             "date_end":   end,
                             predictor:    props.get("mean")})

        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"  [OK]   {out_path.name} ({len(rows)} rows)")
        return True

    except Exception as e:
        print(f"  [ERR]  {predictor} {start}→{end}: {e}")
        return False


def main():
    args = parse_args()
    import ee
    try:
        ee.Initialize()
    except Exception:
        print("GEE credentials not found.")
        print("Opening browser-based authentication (no gcloud required)...")
        ee.Authenticate(auth_mode="notebook")   # prints URL → paste code → done
        ee.Initialize()
        print("Authentication successful.")

    stations_df = pd.read_csv(args.stations)
    # Normalise column names (Air4Thai CSV uses Latitude/Longitude/station_ID)
    stations_df.columns = stations_df.columns.str.strip()
    col_map = {c: c for c in stations_df.columns}
    for c in stations_df.columns:
        cl = c.lower()
        if cl in ("latitude",):
            col_map[c] = "lat"
        elif cl in ("longitude",):
            col_map[c] = "lon"
        elif cl in ("station_id",):
            col_map[c] = "station_id"
    stations_df = stations_df.rename(columns=col_map)

    # Filter to northeastern Thailand
    stations_df = stations_df[
        stations_df["lat"].between(NE_TH_BBOX[1], NE_TH_BBOX[3]) &
        stations_df["lon"].between(NE_TH_BBOX[0], NE_TH_BBOX[2])
    ]
    print(f"Northeastern Thailand stations: {len(stations_df)}")

    features = [
        ee.Feature(
            ee.Geometry.Point([row["lon"], row["lat"]]),
            {"station_id": str(row["station_id"])},
        )
        for _, row in stations_df.iterrows()
    ]
    stations_fc = ee.FeatureCollection(features)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_preds = (list(PRODUCTS.keys())
                    if args.predictors == "all"
                    else [p.strip() for p in args.predictors.split(",")])

    for predictor in target_preds:
        if predictor not in PRODUCTS:
            print(f"Unknown predictor: {predictor}")
            continue
        spec = PRODUCTS[predictor]
        print(f"\n── {predictor} ({spec['temporal']}) ──")

        if spec["temporal"] == "static":
            out_path = out_dir / f"pcd_{predictor}.csv"
            extract_predictor(ee, predictor, spec, stations_fc,
                              args.start, args.end, out_path)
        else:
            for chunk_start, chunk_end in _monthly_chunks(
                    args.start, args.end, args.chunk_months):
                tag = chunk_start.replace("-", "")
                out_path = out_dir / f"pcd_{predictor}_{tag}.csv"
                extract_predictor(ee, predictor, spec, stations_fc,
                                  chunk_start, chunk_end, out_path)
                time.sleep(0.5)   # be gentle with GEE quota


if __name__ == "__main__":
    main()
