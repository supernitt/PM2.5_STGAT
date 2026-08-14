# PM2.5 ST-GAT Pipeline — Northeastern Thailand (Isan)

Two-stage hybrid model: **ST-GAT** (GRU temporal encoder + multi-head GAT) as Stage 1 and **GWR** residual correction as Stage 2, producing daily PM2.5 maps at 1 km resolution across the 20 Isan provinces.

**Study area:** Isan / Khorat plateau — lat 14.0–18.5°N, lon 100.5–106.0°E  
**Study period:** 2023-01-01 → 2025-12-31

---

## Setup

```bash
pip install -r requirements.txt          # installs geemap, earthengine-api, etc.
cd /mnt/Data1/2026_Boom/pm25_stgat      # ALL commands run from this project root
```

---

## Step 1 — Prepare PM2.5 station data

```bash
python scripts/prepare_pm25_pcd.py \
    --pm-dir   PM_station/ \
    --stations data/Air4Thai_station.csv \
    --out      data/pm25_pcd.csv
```

Reads hourly PCD CSV files, aggregates to daily, aligns station IDs with `Air4Thai_station.csv`.

---

## Step 2 — Extract station predictors from GEE

```bash
python scripts/gee_extract_stations.py \
    --stations data/Air4Thai_station.csv \
    --out      data/gee_exports          \
    --start    2023-01-01                \
    --end      2025-12-31
```

> **Note:** Run from `pm25_stgat/` root (not from `scripts/`). On first run GEE will print a browser URL for authentication — log in with the GEE-registered Google account and paste the code back. No `gcloud` CLI needed.

**Products extracted per station-day:**
- AOD (MAIAC MCD19A2, 470 nm, QA-masked)
- TROPOMI: NO₂, SO₂, O₃, CO, HCHO
- ERA5-Land: T2m, RH, WS, BLH, PREC, SSR, SP
- VIIRS FRP, NDVI, elevation (SRTM), population (GPWv4 2020)

Outputs: `data/gee_exports/<predictor>_<start>_<end>.csv` (one file per predictor per 3-month chunk)

**Known GEE issue with TROPOMI:** TROPOMI L3 OFFL stores ~14 per-orbit swaths per day. The script uses a day-by-day Python loop (28 features/call) to stay well under GEE's 5 000-element `getInfo()` limit.

---

## Step 3 — Merge GEE exports into panel

```bash
python scripts/merge_gee_exports.py \
    --gee-dir   data/gee_exports    \
    --pm25-file data/pm25_pcd.csv   \
    --out       data/panel.csv
```

Merges all predictor CSVs with PM2.5 observations on `(station_id, date)`. Missing predictors are forward-filled up to 3 days (configurable in `configs/default.yaml`).

---

## Step 4 — Train and evaluate ST-GAT + GWR

```bash
# Full pipeline (preprocess → train → evaluate → benchmark → map_raster)
python main.py --config configs/default.yaml

# Individual stages
python main.py --config configs/default.yaml --stages preprocess
python main.py --config configs/default.yaml --stages train
python main.py --config configs/default.yaml --stages evaluate
python main.py --config configs/default.yaml --stages benchmark
python main.py --config configs/default.yaml --stages map_raster
```

Stage descriptions:
| Stage | Description |
|---|---|
| `preprocess` | Load panel, filter Isan stations, impute, standardize, VIF filter |
| `train` | Fit ST-GAT (Stage 1) then GWR residual correction (Stage 2) |
| `evaluate` | Random k-fold + site-holdout CV; compute RMSE, MAE, R² |
| `benchmark` | XGBoost, RF, TabNet, STGAT baselines |
| `map_raster` | Daily GeoTIFFs → monthly/seasonal/annual aggregates |

---

## Step 5a — Download predictor rasters from GEE

```bash
python scripts/gee_extract_grids.py
```

Downloads one GeoTIFF per predictor per day **directly to `data/grids/`** using `geemap.ee_export_image()` — no Google Drive or `rclone` needed. Safe to interrupt and re-run (`SKIP_EXISTING=True` skips completed files).

**Products (~16,425 GeoTIFFs + ~75 NDVI composites + 2 static):**
| Predictor | Source | Notes |
|---|---|---|
| `aod` | MAIAC MCD19A2_GRANULES | 470 nm, QA-masked, × 0.001 |
| `no2`, `so2`, `o3`, `co`, `hcho` | Sentinel-5P OFFL L3 | mol/m² |
| `t2m` | ERA5-Land DAILY_AGGR | K → Celsius |
| `rh` | ERA5-Land DAILY_AGGR | derived from T+Td (Magnus formula) |
| `ws` | ERA5-Land DAILY_AGGR | √(u10²+v10²) m/s |
| `blh` | ERA5 HOURLY | 24-hour daily mean |
| `prec` | ERA5-Land DAILY_AGGR | total_precipitation_sum |
| `ssr` | ERA5-Land DAILY_AGGR | surface_solar_radiation_downwards_sum |
| `sp` | ERA5-Land DAILY_AGGR | surface_pressure Pa |
| `frp` | VIIRS VNP14A1 | MaxFRP × 0.1 MW, no-fire → 0 |
| `ndvi` | MODIS MOD13A2 | 16-day composites only; forward-filled at prediction time |
| `elev` | USGS SRTMGL1_003 | static |
| `pop` | CIESIN GPWv411 (2020) | static |

All predictors are exported at **1 km resolution, EPSG:4326** clipped to the Isan boundary.

**Output layout:**
```
data/grids/
├── aod/   aod_2023-01-01.tif  ...
├── no2/   no2_2023-01-01.tif  ...
├── so2/   so2_2023-01-01.tif  ...
├── o3/    o3_2023-01-01.tif   ...
├── co/    co_2023-01-01.tif   ...
├── hcho/  hcho_2023-01-01.tif ...
├── t2m/   t2m_2023-01-01.tif  ...
├── rh/    rh_2023-01-01.tif   ...
├── ws/    ws_2023-01-01.tif   ...
├── blh/   blh_2023-01-01.tif  ...
├── prec/  prec_2023-01-01.tif ...
├── ssr/   ssr_2023-01-01.tif  ...
├── sp/    sp_2023-01-01.tif   ...
├── frp/   frp_2023-01-01.tif  ...
├── ndvi/  ndvi_2023-01-01.tif ... (composite dates only ~75 files)
├── elev.tif   (static)
└── pop.tif    (static)
```

**Alternative — Google Drive batch export (slow connection / large area):**
Uncomment the `submit_drive_daily()` calls at the bottom of `gee_extract_grids.py`. Monitor tasks at [code.earthengine.google.com/tasks](https://code.earthengine.google.com/tasks), then download from Drive manually.

---

## Step 5b — Generate PM2.5 raster maps

```bash
python main.py --config configs/default.yaml --stages map_raster
```

Requires Step 4 (trained model) and Step 5a (grids) to be complete first.

Writes output to `outputs/pm25_predictions/`:
```
outputs/pm25_predictions/
├── daily/      pm25_2023-01-01.tif  ...
├── monthly/    pm25_2023-01.tif     ...
├── seasonal/   pm25_2023_DJF.tif   ...
├── annual/     pm25_2023.tif        ...
└── stats/      spatial_stats.csv
```

---

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `EEException: Please authorize access` | GEE not authenticated | Script auto-calls `ee.Authenticate(auth_mode="notebook")` — open the URL printed, log in, paste code |
| `gcloud: command not found` | Auth mode requires gcloud | Use `auth_mode="notebook"` (already applied) — no gcloud needed |
| `FileNotFoundError: data/Air4Thai_station.csv` | Running from `scripts/` subdir | Always `cd pm25_stgat` first |
| `KeyError: 'lat'` | CSV has `Latitude`/`Longitude` columns | Script auto-normalizes column names after `pd.read_csv()` |
| `Collection query aborted after 5000 elements` | TROPOMI ~14 swaths/day × many stations | Day-by-day Python loop (28 features/call) — already applied |
| `Image.load: Asset ... is not an Image` | GPWv4 is an ImageCollection, not Image | Use `.filterDate("2020-01-01","2021-01-01").first()` — already applied |
| Missing AOD ~90% | Only one 3-month chunk was extracted | Re-run `gee_extract_stations.py` with full 2023–2025 date range |
| `geemap.ee_export_image` hangs | Large image / slow connection | Use Google Drive fallback (`submit_drive_daily()` in `gee_extract_grids.py`) |
