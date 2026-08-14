# Data files in this repository

Only tabular (CSV) data is tracked here. Large binaries — raster grids, GeoTIFF
prediction maps, trained model pickles, shapefiles and the raw PCD Excel files —
are excluded because of GitHub file-size limits.

## Tracked

| File | Rows | Description |
|---|---|---|
| `Air4Thai_station.csv` | 187 | PCD/Air4Thai ground station metadata (id, name, province, lat, lon); the Isan subset is selected by the pipeline. |
| `pcd_pm25_daily.csv` | 99,944 | Daily mean PM2.5 (µg/m³) per station, 2023-01-01 → 2025-12-31. Output of `scripts/prepare_pm25_pcd.py`. |
| `panel.csv` | 99,944 | Final model-ready panel: PM2.5 + all satellite/reanalysis predictors (AOD, TROPOMI NO₂/SO₂/O₃/CO/HCHO, ERA5-Land meteorology, FRP, NDVI, elevation, population) plus derived RH / wind speed / wind direction. Output of `scripts/merge_gee_exports.py`. |
| `gee_exports/*.csv` | 194 files | Per-predictor, per-quarter station extractions from Google Earth Engine. Inputs to the merge step; kept so the panel can be rebuilt without re-running GEE. |

## Not tracked (regenerate locally)

| Path | How to regenerate |
|---|---|
| `PM_station/*.xlsx` | Raw hourly PCD downloads — request from Thai PCD / Air4Thai. |
| `data/grids/` (~1.3 GB) | `python scripts/gee_extract_grids.py` |
| `data/shp/` | Thai provincial boundaries (GADM / Natural Earth). |
| `outputs/pm25_predictions/*.tif` (~660 MB) | `python main.py --stages predict_raster` |
| `outputs/*.pkl`, `outputs/preprocessed_panel.parquet` | `python main.py --config configs/default.yaml` |
