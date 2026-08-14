"""Export daily predictor rasters for Isan (northeastern Thailand) via geemap.

Downloads one GeoTIFF per predictor per day directly to data/grids/ using
geemap.ee_export_image() — no Google Drive or rclone needed.

Study period : 2023-01-01 → 2025-12-31  (3 years)
Study area   : Isan / Khorat plateau (20 provinces, shapefile-clipped)

Output layout:
    data/grids/
    ├── aod/    aod_<YYYY-MM-DD>.tif          (MAIAC 470 nm, QA-masked)
    ├── no2/    no2_<YYYY-MM-DD>.tif          (TROPOMI)
    ├── so2/    so2_<YYYY-MM-DD>.tif
    ├── o3/     o3_<YYYY-MM-DD>.tif
    ├── co/     co_<YYYY-MM-DD>.tif
    ├── hcho/   hcho_<YYYY-MM-DD>.tif
    ├── t2m/    t2m_<YYYY-MM-DD>.tif          (ERA5-Land, Celsius)
    ├── rh/     rh_<YYYY-MM-DD>.tif           (ERA5-Land, derived)
    ├── ws/     ws_<YYYY-MM-DD>.tif           (ERA5-Land, derived)
    ├── blh/    blh_<YYYY-MM-DD>.tif          (ERA5 hourly → daily mean)
    ├── prec/   prec_<YYYY-MM-DD>.tif         (ERA5-Land)
    ├── ssr/    ssr_<YYYY-MM-DD>.tif          (ERA5-Land)
    ├── sp/     sp_<YYYY-MM-DD>.tif           (ERA5-Land)
    ├── frp/    frp_<YYYY-MM-DD>.tif          (VIIRS VNP14A1)
    ├── ndvi/   ndvi_<YYYY-MM-DD>.tif         (MOD13A2, 16-day composites only)
    ├── elev.tif   (static — SRTM 90 m)
    └── pop.tif    (static — GPWv4 2020 epoch)

Runtime: ~1,095 days × 15 daily predictors = ~16,425 GeoTIFFs (plus ~75 NDVI composites).
Safe to interrupt and re-run; SKIP_EXISTING=True skips completed files.

Usage (from pm25_stgat/ project root):
    python scripts/gee_extract_grids.py
"""

import time
from pathlib import Path

import ee
import geemap
import geopandas as gpd
import pandas as pd
from shapely.ops import unary_union
from tqdm.auto import tqdm

# ── GEE project & authentication ──────────────────────────────────────────────
EE_PROJECT = "ee-intaratt"          # ← change to your GEE project ID
try:
    ee.Initialize(project=EE_PROJECT)
except Exception:
    ee.Authenticate(auth_mode="notebook")   # no gcloud required
    ee.Initialize(project=EE_PROJECT)

# ── User settings ──────────────────────────────────────────────────────────────
START_DATE    = "2023-01-01"
END_DATE      = "2026-01-01"        # exclusive end date (exports up to 2025-12-31)
SCALE_M       = 1000                # output resolution in metres (1 km — matches MAIAC AOD)
GRID_DIR      = Path("./data/grids")
SKIP_EXISTING = True
MAX_PIXELS    = int(1e10)
MAX_RETRIES   = 3
RETRY_BACKOFF = 15                  # seconds; doubled each retry
THROTTLE_S    = 1.5                 # seconds between consecutive download calls

GRID_DIR.mkdir(parents=True, exist_ok=True)

# ── Study area: Isan boundary shapefile → EE Geometry ─────────────────────────
_SHP = Path("./data/shp/01boundary_northeast.shp")
if _SHP.exists():
    _gdf   = gpd.read_file(str(_SHP)).to_crs("EPSG:4326")
    _union = unary_union(_gdf.geometry)
    REGION = ee.Geometry.Polygon([list(c) for c in _union.exterior.coords])
    print(f"Region: Isan boundary from {_SHP.name} ({len(_gdf)} provinces)")
else:
    REGION = ee.Geometry.Rectangle([100.5, 14.0, 106.0, 18.5])
    print("Region: Isan bounding box (shapefile not found)")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _with_retry(fn, label=""):
    """Call fn() up to MAX_RETRIES times with exponential back-off."""
    for attempt in range(MAX_RETRIES):
        try:
            return fn()
        except Exception as exc:
            wait = RETRY_BACKOFF * (2 ** attempt)
            if attempt < MAX_RETRIES - 1:
                tqdm.write(f"  [{label}] attempt {attempt+1} failed: {exc}"
                           f" — retrying in {wait}s")
                time.sleep(wait)
            else:
                tqdm.write(f"  [{label}] gave up after {MAX_RETRIES} attempts: {exc}")
                raise


def export_daily(collection, band_out, prefix, scale, out_subdir, dates=None):
    """Download one GeoTIFF per day directly to out_subdir via geemap.

    Parameters
    ----------
    collection : ee.ImageCollection  — filterDate is applied per day.
    band_out   : str  — output band name after rename.
    prefix     : str  — filename prefix (e.g. 'aod', 'co').
    scale      : int  — export resolution in metres.
    out_subdir : Path — local destination folder.
    dates      : DatetimeIndex | None — explicit dates (for sparse composites).
                 None → every day in [START_DATE, END_DATE).
    """
    out_subdir = Path(out_subdir)
    out_subdir.mkdir(parents=True, exist_ok=True)

    if dates is None:
        dates = pd.date_range(START_DATE, END_DATE, inclusive="left", freq="D")

    skipped = 0
    for d in tqdm(dates, desc=prefix, leave=False):
        date_str  = d.strftime("%Y-%m-%d")
        out_path  = out_subdir / f"{prefix}_{date_str}.tif"

        if SKIP_EXISTING and out_path.exists() and out_path.stat().st_size > 0:
            skipped += 1
            continue

        d0  = ee.Date(date_str)
        d1  = d0.advance(1, "day")
        col = collection.filterDate(d0, d1)

        try:
            n_imgs = col.size().getInfo()
        except Exception as exc:
            tqdm.write(f"  [{prefix} {date_str}] size() failed: {exc} — skipping")
            skipped += 1
            continue
        if n_imgs == 0:
            skipped += 1
            continue

        img = col.mean().rename(band_out).clip(REGION).toFloat()

        try:
            _with_retry(
                lambda _img=img, _p=str(out_path): geemap.ee_export_image(
                    _img, _p,
                    region=REGION, scale=scale,
                    crs="EPSG:4326", file_per_band=False,
                ),
                label=f"{prefix} {date_str}",
            )
        except Exception:
            pass

        time.sleep(THROTTLE_S)

    if skipped:
        tqdm.write(f"  [{prefix}] {skipped} days skipped (exists or no data)")


def export_static_image(image, filename, scale):
    """Download a single static GeoTIFF to GRID_DIR."""
    out_path = GRID_DIR / filename
    if SKIP_EXISTING and out_path.exists() and out_path.stat().st_size > 0:
        print(f"  skip (exists): {filename}")
        return
    _with_retry(
        lambda: geemap.ee_export_image(
            image, str(out_path),
            region=REGION, scale=scale,
            crs="EPSG:4326", file_per_band=False,
        ),
        label=filename,
    )
    print(f"  wrote → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. MAIAC AOD (470 nm, QA-masked)
# ══════════════════════════════════════════════════════════════════════════════

def _mask_maiac_qa(img):
    qa          = img.select("AOD_QA")
    cloud_clear = qa.bitwiseAnd(7).eq(1)    # bits 0-2 == 1: clear sky
    return img.updateMask(cloud_clear)

def _scale_maiac(img):
    aod = img.select("Optical_Depth_047").multiply(0.001)
    aod = aod.updateMask(aod.gt(0)).updateMask(aod.lt(3.0))
    return aod.copyProperties(img, ["system:time_start"])

maiac = (ee.ImageCollection("MODIS/061/MCD19A2_GRANULES")
           .filterBounds(REGION)
           .select(["Optical_Depth_047", "AOD_QA"])
           .map(_mask_maiac_qa)
           .map(_scale_maiac))

print("\n── AOD (MAIAC daily, QA-masked) ──")
export_daily(maiac, "aod", "aod", SCALE_M, GRID_DIR / "aod")


# ══════════════════════════════════════════════════════════════════════════════
# 2. TROPOMI trace gases (Sentinel-5P OFFL L3)
# ══════════════════════════════════════════════════════════════════════════════
# Each L3 product stores ~14 per-orbit swaths per day; .mean() composites all
# orbits for that day.  Units are mol/m² — same as the training panel.

print("\n── TROPOMI trace gases ──")

no2_coll = (ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_NO2")
              .filterBounds(REGION)
              .select("NO2_column_number_density"))
export_daily(no2_coll, "no2", "no2", SCALE_M, GRID_DIR / "no2")

so2_coll = (ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_SO2")
              .filterBounds(REGION)
              .select("SO2_column_number_density"))
export_daily(so2_coll, "so2", "so2", SCALE_M, GRID_DIR / "so2")

o3_coll = (ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_O3")
             .filterBounds(REGION)
             .select("O3_column_number_density"))
export_daily(o3_coll, "o3", "o3", SCALE_M, GRID_DIR / "o3")

co_coll = (ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_CO")
             .filterBounds(REGION)
             .select("CO_column_number_density"))
export_daily(co_coll, "co", "co", SCALE_M, GRID_DIR / "co")

hcho_coll = (ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_HCHO")
               .filterBounds(REGION)
               .select("tropospheric_HCHO_column_number_density"))
export_daily(hcho_coll, "hcho", "hcho", SCALE_M, GRID_DIR / "hcho")


# ══════════════════════════════════════════════════════════════════════════════
# 3. ERA5-Land daily aggregated variables
# ══════════════════════════════════════════════════════════════════════════════

era5land = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")

print("\n── ERA5-Land: t2m (K → Celsius) ──")
era5land_t2m = era5land.map(
    lambda img: img.select("temperature_2m")
                   .subtract(273.15)
                   .rename("t2m")
                   .copyProperties(img, ["system:time_start"])
)
export_daily(era5land_t2m, "t2m", "t2m", SCALE_M, GRID_DIR / "t2m")

print("\n── ERA5-Land: prec, ssr, sp (native units) ──")
ERA5L_RAW_VARS = [
    ("total_precipitation_sum",              "prec", "prec"),
    ("surface_solar_radiation_downwards_sum", "ssr",  "ssr"),
    ("surface_pressure",                      "sp",   "sp"),
]
for band_in, band_out, sub in ERA5L_RAW_VARS:
    export_daily(
        era5land.map(lambda img, b=band_in, o=band_out:
                     img.select([b]).rename(o)
                        .copyProperties(img, ["system:time_start"])),
        band_out=band_out, prefix=band_out,
        scale=SCALE_M, out_subdir=GRID_DIR / sub,
    )

print("\n── ERA5-Land: RH (Magnus formula from T2m + D2m) ──")
def _rh_image(img):
    t = img.select("temperature_2m").subtract(273.15)
    d = img.select("dewpoint_temperature_2m").subtract(273.15)
    a, b = 17.625, 243.04
    es_t = t.multiply(a).divide(t.add(b)).exp()
    es_d = d.multiply(a).divide(d.add(b)).exp()
    return (es_d.divide(es_t).multiply(100).clamp(0, 100)
              .rename("rh")
              .copyProperties(img, ["system:time_start"]))

export_daily(era5land.map(_rh_image), "rh", "rh", SCALE_M, GRID_DIR / "rh")

print("\n── ERA5-Land: WS = sqrt(u10² + v10²) ──")
def _ws_image(img):
    u = img.select("u_component_of_wind_10m")
    v = img.select("v_component_of_wind_10m")
    return (u.pow(2).add(v.pow(2)).sqrt()
              .rename("ws")
              .copyProperties(img, ["system:time_start"]))

export_daily(era5land.map(_ws_image), "ws", "ws", SCALE_M, GRID_DIR / "ws")


# ══════════════════════════════════════════════════════════════════════════════
# 4. Boundary-layer height — ERA5 hourly → daily mean
# ══════════════════════════════════════════════════════════════════════════════
# ERA5-Land does not include BLH; use the ERA5 reanalysis hourly product.
# export_daily applies filterDate(d0, d1).mean() which averages the 24 hourly
# images for each day — a flat EE compute graph, no nested ee.List or Algorithms.If.

print("\n── ERA5 hourly: BLH (daily mean) ──")
era5_hourly_blh = (ee.ImageCollection("ECMWF/ERA5/HOURLY")
                     .filterBounds(REGION)
                     .select("boundary_layer_height"))
export_daily(era5_hourly_blh, "blh", "blh", SCALE_M, GRID_DIR / "blh")


# ══════════════════════════════════════════════════════════════════════════════
# 5. VIIRS active fire — daily FRP (MW)
# ══════════════════════════════════════════════════════════════════════════════
# VNP14A1 at 1 km daily; MaxFRP × 0.1 gives fire radiative power in MW.
# No-fire pixels are unmasked to 0 so NaN only indicates missing orbit data.

print("\n── VIIRS VNP14A1: FRP (MW) ──")
fire = (ee.ImageCollection("NASA/VIIRS/002/VNP14A1")
          .filterBounds(REGION)
          .map(lambda img: (img.select("MaxFRP")
                               .updateMask(img.select("MaxFRP").gte(0))
                               .multiply(0.1)
                               .unmask(0)
                               .rename("frp")
                               .copyProperties(img, ["system:time_start"]))))
export_daily(fire, "frp", "frp", SCALE_M, GRID_DIR / "frp")


# ══════════════════════════════════════════════════════════════════════════════
# 6. NDVI — MOD13A2 composite dates only
# ══════════════════════════════════════════════════════════════════════════════
# MOD13A2 provides 16-day composites (~75 files over 3 years, not 1,095).
# Only the actual composite dates are exported; raster_prediction.py
# forward-fills NDVI between composite dates at prediction time.

print("\n── MODIS MOD13A2: NDVI (16-day composites) ──")
ndvi_col = (ee.ImageCollection("MODIS/061/MOD13A2")
              .filterBounds(REGION)
              .select("NDVI")
              .map(lambda img: img.multiply(0.0001)
                                  .rename("ndvi")
                                  .copyProperties(img, ["system:time_start"])))

ndvi_ts_raw = (
    ndvi_col
    .filterDate(START_DATE,
                (pd.Timestamp(END_DATE) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    .aggregate_array("system:time_start")
    .getInfo()
)
ndvi_dates = pd.to_datetime(ndvi_ts_raw, unit="ms").floor("D")
print(f"  NDVI: {len(ndvi_dates)} composite dates between {START_DATE} and {END_DATE}")
export_daily(ndvi_col, "ndvi", "ndvi", SCALE_M, GRID_DIR / "ndvi", dates=ndvi_dates)


# ══════════════════════════════════════════════════════════════════════════════
# 7. Static layers — elevation and population
# ══════════════════════════════════════════════════════════════════════════════

print("\n── Static: elevation (SRTM) ──")
elev = (ee.Image("USGS/SRTMGL1_003")
          .select("elevation").rename("elev")
          .clip(REGION).toFloat())
export_static_image(elev, "elev.tif", SCALE_M)

print("\n── Static: population density (GPWv4 2020) ──")
pop = (ee.ImageCollection("CIESIN/GPWv411/GPW_Population_Density")
         .filterDate("2020-01-01", "2021-01-01")
         .first()
         .select("population_density").rename("pop")
         .clip(REGION).toFloat())
export_static_image(pop, "pop.tif", SCALE_M)

print("\nDone. data/grids/ is ready for the raster prediction stage.")
print("Run: python main.py --config configs/default.yaml --stages map_raster")


# ── Optional: Google Drive batch export ────────────────────────────────────────
# Use when direct geemap downloads are impractical (slow connection, large area).
# Exports run server-side on GEE; download GeoTIFFs from Drive when complete.
# Monitor at: https://code.earthengine.google.com/tasks
# EE task-queue limit: 3,000 concurrent tasks.
# 15 daily predictors × 1,095 days ≈ 16,425 tasks total.

DRIVE_FOLDER  = "PM25_Isan_Grids"
TASK_BATCH_SZ = 500


def submit_drive_daily(collection, band_out, prefix, scale,
                       dates=None, folder=DRIVE_FOLDER):
    """Queue one Export.image.toDrive task per date, in batches."""
    if dates is None:
        dates = pd.date_range(START_DATE, END_DATE, inclusive="left", freq="D")
    tasks = []
    for i, d in enumerate(dates):
        date_str = d.strftime("%Y-%m-%d")
        d0  = ee.Date(date_str)
        d1  = d0.advance(1, "day")
        img = (collection.filterDate(d0, d1)
                         .mean().rename(band_out)
                         .clip(REGION).toFloat())
        desc = f"{prefix}_{date_str}"
        task = ee.batch.Export.image.toDrive(
            image=img, description=desc, folder=folder,
            fileNamePrefix=f"{prefix}/{desc}",
            region=REGION, scale=scale, maxPixels=MAX_PIXELS,
        )
        task.start()
        tasks.append(task)
        if (i + 1) % TASK_BATCH_SZ == 0:
            print(f"  submitted {i+1} tasks for {prefix}")
            input("  Press Enter to submit next batch ...")
    print(f"  queued {len(tasks)} Drive tasks for prefix={prefix}")
    return tasks


# Uncomment to use Drive export instead of direct download:
# submit_drive_daily(maiac,    "aod",  "aod",  SCALE_M)
# submit_drive_daily(no2_coll, "no2",  "no2",  SCALE_M)
# submit_drive_daily(so2_coll, "so2",  "so2",  SCALE_M)
# submit_drive_daily(o3_coll,  "o3",   "o3",   SCALE_M)
# submit_drive_daily(co_coll,  "co",   "co",   SCALE_M)
# submit_drive_daily(hcho_coll,"hcho", "hcho", SCALE_M)
# submit_drive_daily(era5land_t2m, "t2m", "t2m", SCALE_M)
# submit_drive_daily(era5land.map(_rh_image), "rh", "rh", SCALE_M)
# submit_drive_daily(era5land.map(_ws_image), "ws", "ws", SCALE_M)
# submit_drive_daily(era5_hourly_blh, "blh", "blh", SCALE_M)
# submit_drive_daily(fire, "frp", "frp", SCALE_M)
# submit_drive_daily(ndvi_col, "ndvi", "ndvi", SCALE_M, dates=ndvi_dates)
