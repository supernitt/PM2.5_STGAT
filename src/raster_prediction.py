"""Raster-based PM2.5 prediction for the ST-GAT + GWR pipeline.

ST-GAT operates on a directed graph of monitoring stations, so it cannot be
applied pixel-by-pixel like a standalone sklearn/XGBoost model.  Raster
prediction therefore uses a two-step spatial interpolation approach:

  Stage 1 — TPS base field
    Run ST-GAT on the full station panel to obtain daily PM2.5 estimates at
    the 20 Isan monitoring stations.  Thin Plate Spline (TPS) interpolation
    spreads these station values to every land pixel in the output grid.
    TPS is preferred over IDW because it produces smooth continuous surfaces
    with no bullseye/concentric-circle artefacts around station locations,
    while passing exactly through the observed values at each monitor.

  Stage 2 — GWR coefficient correction
    The fitted GWR stage stores daily local regression coefficients
    (intercept, aod_coef, co_coef) at each station.  These are IDW-
    interpolated to every pixel (local coefficients should stay localized),
    then applied using the AOD and CO rasters:
        correction(p) = Σ_j  coef_j(p) · predictor_j_raster(p)
    The final prediction is base(p) + correction(p), clipped to [0, 500].

Expected grid directory layout
-------------------------------
data/grids/
├── aod/aod_<YYYY-MM-DD>.tif      # MAIAC daily (GWR predictor)
├── co/co_<YYYY-MM-DD>.tif        # TROPOMI daily (GWR predictor)
├── elev.tif                       # SRTM static (land mask)
└── pop.tif                        # GPWv4 2020 (population weighting)

Generate these with:
    python scripts/gee_extract_grids.py --out data/grids --start 2023-01-01 --end 2025-12-31

Outputs
-------
outputs/pm25_predictions/
├── pm25_<YYYY-MM-DD>.tif
├── pm25_monthly_<YYYY-MM>.tif
├── pm25_seasonal_<YYYY>_<season>.tif
├── pm25_annual_<YYYY>.tif
└── pm25_exceedance_<name>.tif
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("pm25_stgat")

# Module-level caches — avoids repeated reads of static rasters and station
# predictions across days.
_STATIC_RASTER_CACHE: dict[str, np.ndarray] = {}
_LAND_MASK_CACHE: dict[str, np.ndarray | None] = {}

DATE_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2})")


# =====================================================================
# Optional rasterio import
# =====================================================================
def _import_rasterio():
    try:
        import rasterio
        return rasterio
    except ImportError as e:
        raise ImportError(
            "rasterio is required for raster mode. Run `pip install rasterio`."
        ) from e


# =====================================================================
# File discovery
# =====================================================================
@dataclass
class RasterPaths:
    date: pd.Timestamp
    daily_paths: dict[str, Path]
    static_paths: dict[str, Path]


def discover_dates(grid_dir: Path, gwr_predictors: list[str]) -> list[pd.Timestamp]:
    """Return dates where all GWR predictor rasters have coverage."""
    per_pred: dict[str, set[str]] = {}
    for pred in gwr_predictors:
        d = grid_dir / pred
        if not d.exists():
            raise FileNotFoundError(f"Missing predictor folder: {d}")
        per_pred[pred] = {
            DATE_PATTERN.search(f.name).group(1)
            for f in d.glob(f"{pred}_*.tif")
            if DATE_PATTERN.search(f.name)
        }
    if not per_pred:
        return []
    common = set.intersection(*per_pred.values())
    logger.info("Found %d dates with complete GWR raster coverage.", len(common))
    return sorted(pd.Timestamp(d) for d in common)


def resolve_raster_paths(date: pd.Timestamp, grid_dir: Path,
                         gwr_predictors: list[str],
                         static_predictors: list[str]) -> RasterPaths:
    date_str = date.strftime("%Y-%m-%d")
    daily = {}
    for pred in gwr_predictors:
        exact = grid_dir / pred / f"{pred}_{date_str}.tif"
        if not exact.exists():
            raise FileNotFoundError(f"Missing raster: {exact}")
        daily[pred] = exact
    static = {}
    for pred in static_predictors:
        p = grid_dir / f"{pred}.tif"
        if not p.exists():
            raise FileNotFoundError(f"Missing static raster: {p}")
        static[pred] = p
    return RasterPaths(date=date, daily_paths=daily, static_paths=static)


# =====================================================================
# Raster I/O
# =====================================================================
def _read_raster(path: Path) -> tuple[np.ndarray, dict]:
    rasterio = _import_rasterio()
    with rasterio.open(path) as src:
        arr = src.read(1, masked=True).astype(np.float32).filled(np.nan)
        profile = src.profile.copy()
    return arr, profile


def _read_raster_resampled(path: Path, ref_profile: dict) -> np.ndarray:
    rasterio = _import_rasterio()
    from rasterio.warp import Resampling, reproject
    with rasterio.open(path) as src:
        same = (src.crs == ref_profile["crs"]
                and src.transform == ref_profile["transform"]
                and src.width == ref_profile["width"]
                and src.height == ref_profile["height"])
        if same:
            return src.read(1, masked=True).astype(np.float32).filled(np.nan)
        dst = np.full((ref_profile["height"], ref_profile["width"]), np.nan, dtype=np.float32)
        reproject(source=rasterio.band(src, 1), destination=dst,
                  src_transform=src.transform, src_crs=src.crs,
                  dst_transform=ref_profile["transform"], dst_crs=ref_profile["crs"],
                  resampling=Resampling.bilinear)
        return dst


def write_prediction_raster(y_grid: np.ndarray, ref_profile: dict, out_path: Path) -> None:
    rasterio = _import_rasterio()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = ref_profile.copy()
    profile.update(dtype="float32", count=1, nodata=np.float32(-9999), compress="deflate")
    H, W = y_grid.shape
    if H >= 16 and W >= 16:
        profile.update(tiled=True, blockxsize=16, blockysize=16)
    arr = np.where(np.isnan(y_grid), -9999.0, y_grid).astype(np.float32)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr, 1)


# =====================================================================
# Land mask — Isan boundary shapefile (primary) + SRTM fallback
# =====================================================================
def _rasterize_boundary(shp_path: Path, ref_profile: dict) -> np.ndarray | None:
    """Burn the Isan boundary shapefile onto the prediction grid.

    The shapefile (EPSG:32647 UTM Zone 47N) is reprojected to the raster
    CRS (WGS84) before rasterisation.  Returns a bool (H, W) array where
    True = inside northeastern Thailand, or None on failure.
    """
    try:
        import geopandas as gpd
        from rasterio.features import rasterize as _rasterize

        gdf = gpd.read_file(str(shp_path))
        raster_crs = ref_profile.get("crs")
        target_crs = "EPSG:4326"
        if raster_crs is not None:
            try:
                epsg = raster_crs.to_epsg()
                target_crs = f"EPSG:{epsg}" if epsg else "EPSG:4326"
            except Exception:
                pass
        gdf = gdf.to_crs(target_crs)

        H, W = ref_profile["height"], ref_profile["width"]
        shapes = [(geom, 1) for geom in gdf.geometry
                  if geom is not None and geom.is_valid]
        if not shapes:
            logger.warning("Boundary shapefile has no valid geometries.")
            return None
        mask = _rasterize(
            shapes,
            out_shape=(H, W),
            transform=ref_profile["transform"],
            fill=0,
            dtype=np.uint8,
            all_touched=True,
        )
        n_px = int(mask.sum())
        logger.info("Isan boundary mask: %d pixels (%.1f%% of grid) from %s",
                    n_px, 100.0 * n_px / mask.size, shp_path.name)
        return mask.astype(bool)

    except Exception as exc:
        logger.warning("Boundary rasterisation failed (%s) — falling back to SRTM.", exc)
        return None


def get_land_mask(ref_profile: dict,
                  boundary_shp: Path | None = None,
                  elev_path: Path | None = None) -> np.ndarray | None:
    """Return a boolean (H, W) land mask for northeastern Thailand.

    Priority:
      1. Isan boundary shapefile  (data/shp/01boundary_northeast.shp)
      2. SRTM elevation raster    (NaN = ocean / no data)
      3. None — output is not clipped

    Result is cached in memory; identical (shp, width, height) tuples
    reuse the cached mask across all days.
    """
    key = (str(boundary_shp), str(elev_path),
           ref_profile.get("width"), ref_profile.get("height"))
    if key not in _LAND_MASK_CACHE:
        mask = None

        # 1. Shapefile mask (preferred — exact Isan polygon)
        if boundary_shp is not None and Path(boundary_shp).exists():
            mask = _rasterize_boundary(Path(boundary_shp), ref_profile)

        # 2. SRTM fallback
        if mask is None and elev_path is not None and Path(elev_path).exists():
            try:
                arr = _read_raster_resampled(Path(elev_path), ref_profile)
                mask = ~np.isnan(arr)
                logger.warning("Using SRTM land mask — boundary shapefile unavailable.")
            except Exception as exc:
                logger.warning("SRTM mask also failed: %s", exc)

        if mask is None:
            logger.warning("No land mask — outputs will not be clipped to Isan boundary.")

        _LAND_MASK_CACHE[key] = mask
    return _LAND_MASK_CACHE[key]


# Keep old name as thin wrapper for backward compatibility
def _get_or_create_land_mask(elev_path: Path, ref_profile: dict) -> np.ndarray | None:
    return get_land_mask(ref_profile, boundary_shp=None, elev_path=elev_path)


# =====================================================================
# IDW gap-fill
# =====================================================================
def fill_gaps_in_raster(arr: np.ndarray, land_mask: np.ndarray | None = None,
                        k: int = 10, power: float = 2.0) -> np.ndarray:
    """Fill NaN land pixels using IDW from k nearest valid pixels."""
    from scipy.spatial import cKDTree
    valid = ~np.isnan(arr)
    fill_target = (~valid & land_mask) if land_mask is not None else ~valid
    if not fill_target.any():
        result = arr.copy()
        if land_mask is not None:
            result[~land_mask] = np.nan
        return result.astype(np.float32)
    if not valid.any():
        return arr
    H, W = arr.shape
    rows, cols = np.indices((H, W))
    src_pts = np.column_stack([rows[valid].ravel(), cols[valid].ravel()]).astype(np.float32)
    src_vals = arr[valid].ravel().astype(np.float32)
    tgt_pts = np.column_stack([rows[fill_target].ravel(),
                                cols[fill_target].ravel()]).astype(np.float32)
    tree = cKDTree(src_pts)
    k_use = min(k, len(src_pts))
    dists, idxs = tree.query(tgt_pts, k=k_use)
    if k_use == 1:
        dists = dists[:, None]; idxs = idxs[:, None]
    weights = np.float32(1.0) / (dists.astype(np.float32) ** power + np.float32(1e-9))
    weights /= weights.sum(axis=1, keepdims=True)
    filled_vals = (weights * src_vals[idxs]).sum(axis=1)
    filled = arr.copy()
    filled[fill_target] = filled_vals
    if land_mask is not None:
        filled[~land_mask] = np.nan
    return filled.astype(np.float32)


# =====================================================================
# Geometry helpers
# =====================================================================
def _pixel_coordinates(shape: tuple[int, int], profile: dict) -> np.ndarray:
    """Return (N_pixels, 2) array of (lon, lat) for every pixel center."""
    rasterio = _import_rasterio()
    from rasterio.transform import xy
    from rasterio.warp import transform as warp_transform
    H, W = shape
    r, c = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    xs, ys = xy(profile["transform"], r.ravel(), c.ravel(), offset="center")
    xs, ys = np.asarray(xs), np.asarray(ys)
    crs = profile.get("crs")
    if crs is not None and crs.to_epsg() != 4326:
        xs, ys = warp_transform(crs, "EPSG:4326", xs.tolist(), ys.tolist())
        xs, ys = np.asarray(xs), np.asarray(ys)
    return np.column_stack([xs, ys])


def _idw_interpolate(target_xy: np.ndarray, source_xy: np.ndarray,
                     source_values: np.ndarray, k: int = 8,
                     power: float = 2.0) -> np.ndarray:
    """IDW from M sources to N targets. Returns (N, P) if source_values is (M, P)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(source_xy)
    k_use = min(k, len(source_xy))
    dists, idxs = tree.query(target_xy, k=k_use)
    if k_use == 1:
        dists = dists[:, None]; idxs = idxs[:, None]
    weights = 1.0 / (dists ** power + 1e-9)
    weights /= weights.sum(axis=1, keepdims=True)
    vals = source_values if source_values.ndim == 2 else source_values[:, None]
    return np.einsum("nk,nkp->np", weights.astype(np.float32),
                     vals[idxs].astype(np.float32))


def _tps_interpolate(target_xy: np.ndarray, source_xy: np.ndarray,
                     source_values: np.ndarray) -> np.ndarray:
    """Thin Plate Spline interpolation from M source points to N target points.

    Returns (N, P) matching the shape convention of _idw_interpolate so the
    two functions are drop-in replacements for each other.

    TPS minimises the bending energy of the interpolating surface, producing
    smooth maps that pass exactly through each station value and have no
    bullseye artefacts.  With ~20 stations the linear system is tiny and the
    evaluation cost scales only with the number of target pixels.
    """
    from scipy.interpolate import RBFInterpolator
    squeeze = source_values.ndim == 1
    d = source_values[:, None].astype(np.float64) if squeeze else source_values.astype(np.float64)
    rbf = RBFInterpolator(
        source_xy.astype(np.float64),
        d,
        kernel="thin_plate_spline",
    )
    out = rbf(target_xy.astype(np.float64)).astype(np.float32)
    return out   # (N, P)


# =====================================================================
# ST-GAT + GWR raster prediction for one day
# =====================================================================
def predict_stgat_gwr_day(hybrid_obj,
                           date: pd.Timestamp,
                           station_day_df: pd.DataFrame,
                           X_gwr: np.ndarray,
                           ref_profile: dict,
                           gwr_pred_names: list[str],
                           k_neighbors: int = 8,
                           power: float = 2.0,
                           gwr_mean: np.ndarray | None = None,
                           gwr_scale: np.ndarray | None = None,
                           log_transform: bool = True) -> tuple[np.ndarray, bool]:
    """Predict one day's PM2.5 raster from the fitted HybridSTGATGWR.

    Parameters
    ----------
    hybrid_obj    : fitted HybridSTGATGWR instance
    date          : date being predicted
    station_day_df: rows from panel for this date — must have columns
                    [station_id, lat, lon, stgat_pred]
    X_gwr         : (H, W, P) stack of GWR predictor rasters (aod, co) for this day,
                    in raw physical units (as read from the GeoTIFFs)
    ref_profile   : rasterio profile from the first GWR predictor raster
    gwr_pred_names: ordered list of predictor names in X_gwr (e.g. ['aod', 'co'])
    k_neighbors   : k for IDW interpolation
    gwr_mean, gwr_scale : (P,) StandardScaler mean_/scale_ entries for
                    gwr_pred_names, in the same order. The GWR stage was fit
                    on standardized predictors (main.py standardizes the full
                    panel before training), so the raw pixel values must be
                    put on that same z-scored footing before being multiplied
                    by the fitted coefficients — otherwise the correction is
                    off by whatever the raw-vs-standardized scale gap is.
    log_transform : if True, apply expm1() to convert the summed log1p-space
                    prediction (TPS base + GWR correction, both computed in
                    log space since the model trains on log1p(PM2.5)) back to
                    µg/m³. Must happen once, after the two stages are summed,
                    not on each stage separately.

    Returns
    -------
    y_grid   : (H, W) float32 prediction array in µg/m³ (or log space if
               log_transform=False)
    used_gwr : True if GWR correction was applied
    """
    H, W, _ = X_gwr.shape
    grid_xy = _pixel_coordinates((H, W), ref_profile)   # (H*W, 2) lon/lat

    station_xy = station_day_df[["lon", "lat"]].to_numpy(dtype=np.float32)
    station_base = station_day_df["stgat_pred"].to_numpy(dtype=np.float32)

    # ── Stage 1: TPS of ST-GAT station predictions to every pixel ───────
    # TPS produces smooth surfaces without IDW's bullseye artefacts while
    # passing exactly through each station's predicted value.
    base_flat = _tps_interpolate(grid_xy, station_xy, station_base)   # (H*W, 1)
    base_grid = base_flat.reshape(H, W)    # (H, W); log1p-space, may be < 0

    # ── Stage 2: GWR coefficient correction ──────────────────────────────
    # gwr_output_ lives on the hybrid wrapper itself (set in HybridSTGATGWR.fit),
    # not on the plain GWRStage2 config object held at hybrid_obj.gwr.
    gwr_out = getattr(hybrid_obj, "gwr_output_", None)
    daily_results = gwr_out.daily_results if gwr_out is not None else {}
    res = daily_results.get(pd.Timestamp(date))
    used_gwr = False

    if res is not None and getattr(res, "fitted", False) and res.coefficients is not None:
        coef_df = res.coefficients
        _meta = {"lon", "lat", "station_id"}
        coef_cols = [c for c in coef_df.columns if c not in _meta]
        sta_xy_gwr = coef_df[["lon", "lat"]].to_numpy(dtype=np.float32)
        sta_coefs  = coef_df[coef_cols].to_numpy(dtype=np.float32)  # (N, 1+P)

        # IDW coefficients from station locations to all pixels
        coef_at_pixels = _idw_interpolate(
            grid_xy, sta_xy_gwr, sta_coefs, k=k_neighbors, power=power
        )  # (H*W, 1+P)

        # Put the raw predictor rasters on the same standardized footing the
        # GWR coefficients were fit on.
        X_flat = X_gwr.reshape(-1, X_gwr.shape[-1]).astype(np.float32)  # (H*W, P)
        if gwr_mean is not None and gwr_scale is not None:
            X_flat = (X_flat - gwr_mean.astype(np.float32)) / gwr_scale.astype(np.float32)

        # Build [1, aod, co, ...] augmented pixel matrix
        X_aug  = np.column_stack([np.ones(len(X_flat), dtype=np.float32), X_flat])

        # correction(pixel) = sum_j coef_j(pixel) * predictor_j(pixel)
        correction_flat = np.einsum("ij,ij->i",
                                    coef_at_pixels.astype(np.float32),
                                    X_aug.astype(np.float32))
        base_grid = base_grid + correction_flat.reshape(H, W)
        used_gwr = True

    if log_transform:
        base_grid = np.expm1(base_grid)
    base_grid = np.maximum(base_grid, 0)   # TPS/GWR can extrapolate negative

    return base_grid.astype(np.float32), used_gwr


# =====================================================================
# Pre-compute ST-GAT station predictions for the full panel
# =====================================================================
def compute_station_predictions(hybrid_obj, panel_df: pd.DataFrame,
                                 station_id_col: str, date_col: str,
                                 lat_col: str, lon_col: str) -> pd.DataFrame:
    """Run ST-GAT on the full panel and return a station-day DataFrame.

    Columns: station_id, date, lat, lon, stgat_pred
    Called once before the per-day raster loop to avoid repeated inference.
    """
    logger.info("Running ST-GAT inference on full panel (%d rows)...", len(panel_df))
    preds = hybrid_obj.stgat.predict(panel_df)   # array aligned with panel_df rows
    result = panel_df[[station_id_col, date_col, lat_col, lon_col]].copy()
    result["stgat_pred"] = preds
    logger.info("ST-GAT station predictions ready.")
    return result


# =====================================================================
# Per-day worker
# =====================================================================
def _predict_day_task(date: pd.Timestamp,
                      out_path: Path,
                      grid_dir: Path,
                      gwr_predictors: list[str],
                      static_predictors: list[str],
                      station_preds: pd.DataFrame,
                      date_col: str,
                      hybrid_obj,
                      k_neighbors: int,
                      skip_existing: bool,
                      boundary_shp: Path | None = None,
                      gwr_mean: np.ndarray | None = None,
                      gwr_scale: np.ndarray | None = None,
                      log_transform: bool = True) -> tuple[pd.Timestamp, str, bool]:
    if skip_existing and out_path.exists():
        return date, "skipped", False

    try:
        paths = resolve_raster_paths(date, grid_dir, gwr_predictors, static_predictors)
    except FileNotFoundError as exc:
        logger.warning("Skipping %s: %s", date.date(), exc)
        return date, "missing", False

    # Stack GWR predictor rasters (aod, co) into (H, W, P)
    layers, ref_profile = [], None
    for pred in gwr_predictors:
        arr, profile = _read_raster(paths.daily_paths[pred])
        if ref_profile is None:
            ref_profile = profile
        layers.append(arr)
    X_gwr = np.stack(layers, axis=-1)   # (H, W, P)

    # Station predictions for this date
    day_stations = station_preds[station_preds[date_col] == date]
    if day_stations.empty:
        logger.warning("No ST-GAT station predictions for %s — skipping.", date.date())
        return date, "missing", False

    try:
        y_grid, used_gwr = predict_stgat_gwr_day(
            hybrid_obj, date, day_stations, X_gwr, ref_profile,
            gwr_pred_names=gwr_predictors, k_neighbors=k_neighbors,
            gwr_mean=gwr_mean, gwr_scale=gwr_scale, log_transform=log_transform,
        )
    except Exception as exc:
        logger.error("Prediction failed for %s: %s", date.date(), exc)
        return date, "error", False

    # Physical bounds
    y_grid = np.clip(y_grid, np.float32(0.0), np.float32(500.0))

    # Mask and IDW gap-fill using Isan boundary shapefile (primary) or SRTM (fallback)
    elev_path = paths.static_paths.get("elev")
    land_mask = get_land_mask(
        ref_profile,
        boundary_shp=boundary_shp,
        elev_path=Path(elev_path) if elev_path else None,
    )
    if land_mask is not None:
        y_grid[~land_mask] = np.nan          # zero-out pixels outside Isan boundary
        y_grid = fill_gaps_in_raster(y_grid, land_mask)

    write_prediction_raster(y_grid, ref_profile, out_path)
    return date, "written", used_gwr


# =====================================================================
# Driver: predict every available day
# =====================================================================
def predict_all_days_raster(hybrid_obj,
                             panel_df: pd.DataFrame,
                             grid_dir: str | Path,
                             output_dir: str | Path,
                             gwr_predictors: list[str],
                             static_predictors: list[str],
                             cols: dict,
                             boundary_shp: str | Path | None = None,
                             dates: Optional[Iterable[pd.Timestamp]] = None,
                             skip_existing: bool = True,
                             k_neighbors: int = 8,
                             n_jobs: int = -1,
                             scaler=None,
                             scaler_predictors: list[str] | None = None,
                             log_transform: bool = True) -> tuple[list[Path], pd.DataFrame]:
    """Predict PM2.5 rasters for all available dates and write GeoTIFFs.

    Parameters
    ----------
    hybrid_obj       : fitted HybridSTGATGWR
    panel_df         : full station-day panel (for ST-GAT sequence input)
    grid_dir         : folder with aod/, co/, elev.tif, pop.tif
    output_dir       : where to write pm25_<date>.tif files
    gwr_predictors   : list of daily GWR predictor names (e.g. ['aod', 'co'])
    static_predictors: list of static raster names (e.g. ['elev', 'pop'])
    cols             : column name config dict from default.yaml
    dates            : optional explicit date list; default = auto-discover
    skip_existing    : skip dates whose output already exists
    k_neighbors      : IDW neighbourhood size for both base and GWR correction
    scaler           : StandardScaler fitted on the training panel's predictors
                       (used to standardize the raw AOD/CO rasters before the
                       GWR correction term, matching how GWR was trained)
    scaler_predictors: predictor order the scaler was fit on — needed to look
                       up the mean_/scale_ entries for gwr_predictors
    log_transform    : apply expm1() to convert log1p predictions to µg/m³

    Returns
    -------
    (written_paths, day_log_df)
    """
    import os
    grid_dir   = Path(grid_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gwr_mean = gwr_scale = None
    if scaler is not None and scaler_predictors is not None:
        idx = [scaler_predictors.index(p) for p in gwr_predictors]
        gwr_mean  = np.asarray(scaler.mean_)[idx]
        gwr_scale = np.asarray(scaler.scale_)[idx]

    if dates is None:
        dates = discover_dates(grid_dir, gwr_predictors)
    else:
        dates = sorted(pd.Timestamp(d) for d in dates)

    # Pre-compute all station predictions in one forward pass
    station_preds = compute_station_predictions(
        hybrid_obj, panel_df,
        station_id_col=cols["station_id"],
        date_col=cols["date"],
        lat_col=cols["lat"],
        lon_col=cols["lon"],
    )
    # Ensure date column is Timestamp for fast lookup
    station_preds[cols["date"]] = pd.to_datetime(station_preds[cols["date"]])

    n_workers = os.cpu_count() if n_jobs < 0 else max(1, n_jobs)
    n_total   = len(dates)
    logger.info("Raster prediction: %d dates, %d worker threads", n_total, n_workers)

    tasks = {
        date: output_dir / f"pm25_{date.strftime('%Y-%m-%d')}.tif"
        for date in dates
    }
    written: list[Path] = []
    day_log_rows: list[dict] = []
    n_gwr = n_base = n_skip = 0

    _boundary_shp = Path(boundary_shp) if boundary_shp else None

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        future_map = {
            executor.submit(
                _predict_day_task,
                date, out_path, grid_dir, gwr_predictors, static_predictors,
                station_preds, cols["date"], hybrid_obj, k_neighbors, skip_existing,
                _boundary_shp, gwr_mean, gwr_scale, log_transform,
            ): date
            for date, out_path in tasks.items()
        }
        for i, future in enumerate(as_completed(future_map), start=1):
            try:
                date, status, used_gwr = future.result()
            except Exception as exc:
                logger.error("Day %s failed: %s", future_map[future].date(), exc)
                continue
            day_log_rows.append({"date": date, "status": status, "used_gwr": used_gwr})
            if status == "written":
                written.append(tasks[date])
                n_gwr += int(used_gwr)
                n_base += int(not used_gwr)
            elif status == "skipped":
                n_skip += 1
            if i % 50 == 0 or i == n_total:
                logger.info("Processed %d / %d days", i, n_total)

    logger.info("Raster summary: %d written (%d with GWR, %d base-IDW), %d skipped.",
                len(written), n_gwr, n_base, n_skip)
    day_log_df = (pd.DataFrame(day_log_rows).sort_values("date").reset_index(drop=True))
    return written, day_log_df


# =====================================================================
# Aggregation: daily → monthly / seasonal / annual
# =====================================================================
def _thai_season(date: pd.Timestamp) -> str:
    m = date.month
    if m in (11, 12, 1, 2):  return "cool_dry"
    if m in (3, 4, 5):        return "hot_dry"
    return "wet_monsoon"


def _stack_and_mean(paths: list[Path], min_valid: int) -> tuple[np.ndarray, dict]:
    rasterio = _import_rasterio()
    arrs, profile = [], None
    for p in paths:
        with rasterio.open(p) as src:
            a = src.read(1, masked=True).astype(np.float32).filled(np.nan)
            if profile is None:
                profile = src.profile.copy()
        arrs.append(a)
    stack = np.stack(arrs, axis=0)
    valid_count = np.sum(~np.isnan(stack), axis=0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(stack, axis=0)
    mean[valid_count < min_valid] = np.nan
    return mean, profile


def aggregate_daily_rasters(daily_dir: str | Path, output_dir: str | Path,
                             min_valid_days_per_month: int = 7,
                             save_monthly: bool = True,
                             save_seasonal: bool = True,
                             boundary_shp: str | Path | None = None,
                             land_mask_path: str | Path | None = None) -> dict[str, list[Path]]:
    """Average daily GeoTIFFs into monthly and seasonal mean rasters."""
    daily_dir  = Path(daily_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(daily_dir.glob("pm25_*.tif"))
    if not files:
        logger.warning("No daily rasters found in %s", daily_dir)
        return {"monthly": [], "seasonal": []}

    by_month: dict[str, list[Path]]  = {}
    by_season: dict[str, list[Path]] = {}
    for f in files:
        m = DATE_PATTERN.search(f.name)
        if not m:
            continue
        date = pd.Timestamp(m.group(1))
        by_month.setdefault(f"{date.year}-{date.month:02d}", []).append(f)
        by_season.setdefault(f"{date.year}_{_thai_season(date)}", []).append(f)

    def _gap_fill(arr, profile):
        lm = get_land_mask(
            profile,
            boundary_shp=Path(boundary_shp) if boundary_shp else None,
            elev_path=Path(land_mask_path) if land_mask_path else None,
        )
        return fill_gaps_in_raster(arr, lm) if lm is not None else arr

    monthly_paths, seasonal_paths = [], []

    if save_monthly:
        for ym, paths in sorted(by_month.items()):
            arr, profile = _stack_and_mean(paths, min_valid_days_per_month)
            arr = _gap_fill(arr, profile)
            out = output_dir / f"pm25_monthly_{ym}.tif"
            write_prediction_raster(arr, profile, out)
            monthly_paths.append(out)
        logger.info("Wrote %d monthly rasters.", len(monthly_paths))

    if save_seasonal:
        for sy, paths in sorted(by_season.items()):
            arr, profile = _stack_and_mean(paths, min_valid_days_per_month)
            arr = _gap_fill(arr, profile)
            out = output_dir / f"pm25_seasonal_{sy}.tif"
            write_prediction_raster(arr, profile, out)
            seasonal_paths.append(out)
        logger.info("Wrote %d seasonal rasters.", len(seasonal_paths))

    return {"monthly": monthly_paths, "seasonal": seasonal_paths}


def aggregate_annual_rasters(daily_dir: str | Path, output_dir: str | Path,
                              min_valid_days_per_year: int = 180,
                              boundary_shp: str | Path | None = None,
                              land_mask_path: str | Path | None = None) -> list[Path]:
    """Average daily GeoTIFFs into annual mean rasters (one per year)."""
    daily_dir  = Path(daily_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    by_year: dict[int, list[Path]] = {}
    for f in sorted(daily_dir.glob("pm25_*.tif")):
        m = DATE_PATTERN.search(f.name)
        if m:
            by_year.setdefault(pd.Timestamp(m.group(1)).year, []).append(f)
    if not by_year:
        logger.warning("No daily rasters found for annual aggregation.")
        return []
    annual_paths = []
    for year, paths in sorted(by_year.items()):
        arr, profile = _stack_and_mean(paths, min_valid_days_per_year)
        lm = get_land_mask(
            profile,
            boundary_shp=Path(boundary_shp) if boundary_shp else None,
            elev_path=Path(land_mask_path) if land_mask_path else None,
        )
        if lm is not None:
            arr = fill_gaps_in_raster(arr, lm)
        out = output_dir / f"pm25_annual_{year}.tif"
        write_prediction_raster(arr, profile, out)
        annual_paths.append(out)
        logger.info("Annual %d: %.1f%% valid pixels → %s",
                    year, 100.0 * float(np.mean(~np.isnan(arr))), out.name)
    logger.info("Wrote %d annual rasters.", len(annual_paths))
    return annual_paths


# =====================================================================
# WHO / Thailand NAAQS exceedance fraction maps
# =====================================================================
EXCEEDANCE_THRESHOLDS: dict[str, float] = {
    "who_24hr":  15.0,   # WHO 2021 AQG
    "thai_24hr": 37.5,   # Thailand NAAQS (PCD, revised 2021)
}


def compute_exceedance_fraction_maps(daily_dir: str | Path, output_dir: str | Path,
                                      thresholds: dict[str, float] | None = None,
                                      ) -> dict[str, Path]:
    """Fraction of days each pixel exceeds WHO and Thailand PM2.5 thresholds."""
    rasterio = _import_rasterio()
    daily_dir  = Path(daily_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if thresholds is None:
        thresholds = EXCEEDANCE_THRESHOLDS
    daily_files = [f for f in sorted(daily_dir.glob("pm25_*.tif"))
                   if DATE_PATTERN.search(f.name)]
    if not daily_files:
        logger.warning("No daily rasters for exceedance maps.")
        return {}
    logger.info("Computing exceedance maps from %d daily rasters...", len(daily_files))
    exc_counts: dict[str, np.ndarray | None] = {n: None for n in thresholds}
    valid_count: np.ndarray | None = None
    profile = None
    for f in daily_files:
        with rasterio.open(f) as src:
            arr = src.read(1, masked=True).astype(np.float32).filled(np.nan)
            if profile is None:
                profile = src.profile.copy()
        vm = ~np.isnan(arr)
        if valid_count is None:
            valid_count = vm.astype(np.int32)
            for n in thresholds:
                exc_counts[n] = np.zeros(arr.shape, dtype=np.int32)
        else:
            valid_count += vm.astype(np.int32)
        for n, thr in thresholds.items():
            exc_counts[n] += ((arr > thr) & vm).astype(np.int32)
    if valid_count is None or profile is None:
        return {}
    out_paths: dict[str, Path] = {}
    for n, ec in exc_counts.items():
        with np.errstate(invalid="ignore"):
            frac = np.where(valid_count > 0,
                            ec.astype(np.float32) / valid_count.clip(min=1),
                            np.nan).astype(np.float32)
        frac[valid_count == 0] = np.nan
        out = output_dir / f"pm25_exceedance_{n}.tif"
        write_prediction_raster(frac, profile, out)
        out_paths[n] = out
        vf = frac[~np.isnan(frac)]
        if vf.size > 0:
            logger.info("Exceedance [%s > %.1f µg/m³]: mean %.1f%% of days",
                        n, thresholds[n], float(np.mean(vf)) * 100)
    return out_paths


# =====================================================================
# XGBoost-GWR pixel-by-pixel raster prediction
# =====================================================================
_SIGMA_CLIP: float = 5.0  # max standardised predictor value (prevents extrapolation artefacts)


def _find_latest_raster(pred_dir: Path, pred: str,
                        date: pd.Timestamp) -> Optional[Path]:
    """Return the most recent raster for pred on or before date (for forward-fill)."""
    target_str = date.strftime("%Y-%m-%d")
    candidates = sorted(pred_dir.glob(f"{pred}_*.tif"))
    for path in reversed(candidates):
        m = DATE_PATTERN.search(path.name)
        if m and m.group(1) <= target_str:
            return path
    return None


def discover_dates_xgb(grid_dir: Path, raster_predictors: list[str]) -> list[pd.Timestamp]:
    """Find dates with complete daily raster coverage (sparse-predictor aware).

    Predictors with < 50% of the max file count (e.g. NDVI 16-day composites)
    are detected as sparse and excluded from the intersection — they are
    forward-filled at prediction time by resolve_paths_xgb().
    """
    per_pred: dict[str, set[str]] = {}
    for pred in raster_predictors:
        d = grid_dir / pred
        if not d.exists():
            raise FileNotFoundError(f"Missing predictor folder: {d}")
        per_pred[pred] = {
            DATE_PATTERN.search(f.name).group(1)
            for f in d.glob(f"{pred}_*.tif")
            if DATE_PATTERN.search(f.name)
        }
    if not per_pred:
        return []
    max_n   = max(len(dates) for dates in per_pred.values())
    primary = {p for p, dates in per_pred.items() if len(dates) >= 0.5 * max_n}
    sparse  = set(per_pred) - primary
    if sparse:
        logger.info("Sparse predictors (forward-filled, excluded from intersection): %s",
                    sorted(sparse))
    common = set.intersection(*(per_pred[p] for p in primary))
    logger.info("XGBoost raster: found %d dates with complete predictor coverage.", len(common))
    return sorted(pd.Timestamp(d) for d in common)


def resolve_paths_xgb(date: pd.Timestamp, grid_dir: Path,
                      raster_daily: list[str],
                      static_predictors: list[str]) -> RasterPaths:
    """Resolve raster file paths for one date with forward-fill for sparse predictors."""
    date_str = date.strftime("%Y-%m-%d")
    daily = {}
    for pred in raster_daily:
        exact = grid_dir / pred / f"{pred}_{date_str}.tif"
        if exact.exists():
            daily[pred] = exact
        else:
            filled = _find_latest_raster(grid_dir / pred, pred, date)
            if filled is None:
                raise FileNotFoundError(
                    f"Missing raster (no earlier file to forward-fill): {exact}"
                )
            daily[pred] = filled
    static = {}
    for pred in static_predictors:
        p = grid_dir / f"{pred}.tif"
        if not p.exists():
            raise FileNotFoundError(f"Missing static raster: {p}")
        static[pred] = p
    return RasterPaths(date=date, daily_paths=daily, static_paths=static)


_TEMPORAL_PREDS = frozenset({"doy_sin", "doy_cos"})


def stack_predictors_xgb(date: pd.Timestamp, paths: RasterPaths,
                          predictor_order: list[str]) -> tuple[np.ndarray, dict]:
    """Stack all predictors for one date into (H, W, P).

    Handles daily rasters, static rasters (cached), and temporal encodings
    (doy_sin/doy_cos computed from date and broadcast as constant arrays).
    The predictor_order must match the order used during XGBoost training.
    """
    doy = date.day_of_year
    temporal_vals = {
        "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
        "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
    }

    # Two-pass build: first collect real rasters to establish ref_profile,
    # then fill temporal constants (need H, W from ref_profile).
    slots: list = [None] * len(predictor_order)
    ref_profile: dict | None = None

    for i, pred in enumerate(predictor_order):
        if pred in _TEMPORAL_PREDS:
            continue  # defer until ref_profile is known

        if pred in paths.daily_paths:
            path = paths.daily_paths[pred]
            is_static = False
        elif pred in paths.static_paths:
            path = paths.static_paths[pred]
            is_static = True
        else:
            raise KeyError(f"Predictor '{pred}' not found in raster paths.")

        if ref_profile is None:
            arr, ref_profile = _read_raster(path)
        elif is_static:
            cache_key = f"{path}|{ref_profile.get('width')}x{ref_profile.get('height')}"
            if cache_key in _STATIC_RASTER_CACHE:
                arr = _STATIC_RASTER_CACHE[cache_key]
            else:
                arr = _read_raster_resampled(path, ref_profile)
                _STATIC_RASTER_CACHE[cache_key] = arr
        else:
            arr = _read_raster_resampled(path, ref_profile)

        slots[i] = arr

    if ref_profile is None:
        raise ValueError("predictor_order contains only temporal features — no real rasters.")

    H, W = ref_profile["height"], ref_profile["width"]
    for i, pred in enumerate(predictor_order):
        if pred in _TEMPORAL_PREDS:
            slots[i] = np.full((H, W), temporal_vals[pred], dtype=np.float32)

    return np.stack(slots, axis=-1), ref_profile  # (H, W, P)


def predict_xgb_gwr_raster_day(xgb_gwr_obj,
                                date: pd.Timestamp,
                                X: np.ndarray,
                                ref_profile: dict,
                                scaler=None,
                                k_neighbors: int = 8,
                                power: float = 2.0,
                                log_transform: bool = True) -> tuple[np.ndarray, bool]:
    """Pixel-by-pixel XGBoost prediction + GWR residual correction for one day.

    Parameters
    ----------
    xgb_gwr_obj  : fitted HybridXGBGWR instance
    date         : date being predicted
    X            : (H, W, P) predictor stack in training feature order
    ref_profile  : rasterio profile from the first raster (for pixel coordinates)
    scaler       : sklearn StandardScaler fitted on training panel (optional)
    log_transform: if True, apply expm1() to convert from log1p space to µg/m³

    Returns
    -------
    y_grid   : (H, W) float32 PM2.5 array in µg/m³ (or log space if log_transform=False)
    used_gwr : True if GWR correction was applied
    """
    H, W, P = X.shape
    X_flat = X.reshape(-1, P)                          # (N, P)
    valid  = ~np.isnan(X_flat).any(axis=1)             # (N,)

    # Scale once; reuse for both XGBoost and GWR correction
    Xv_scaled: np.ndarray | None = None
    if valid.any():
        Xv_raw = X_flat[valid]
        if scaler is not None:
            Xv_scaled = np.clip(
                scaler.transform(Xv_raw).astype(np.float32),
                -_SIGMA_CLIP, _SIGMA_CLIP,
            )
        else:
            Xv_scaled = Xv_raw.astype(np.float32)

    y_flat = np.full(X_flat.shape[0], np.nan, dtype=np.float32)
    if Xv_scaled is not None:
        y_flat[valid] = xgb_gwr_obj.xgb.predict(Xv_scaled).astype(np.float32)

    # ── GWR Stage-2 correction ────────────────────────────────────────
    used_gwr = False
    gwr_out  = getattr(xgb_gwr_obj, "gwr_output_", None)
    if gwr_out is not None and Xv_scaled is not None:
        res = gwr_out.daily_results.get(pd.Timestamp(date))
        if res is not None and getattr(res, "fitted", False) and res.coefficients is not None:
            _meta      = {"lon", "lat", "station_id"}
            coef_cols  = [c for c in res.coefficients.columns if c not in _meta]
            active_preds = coef_cols[1:]   # strip leading "intercept"

            sta_xy    = res.coefficients[["lon", "lat"]].to_numpy(dtype=np.float32)
            sta_coefs = res.coefficients[coef_cols].to_numpy(dtype=np.float32)

            grid_xy   = _pixel_coordinates((H, W), ref_profile)
            coef_grid = _idw_interpolate(grid_xy, sta_xy, sta_coefs,
                                         k=k_neighbors, power=power)  # (N, 1+P_gwr)

            pred_list = xgb_gwr_obj.predictors
            pred_idx  = [pred_list.index(p) for p in active_preds]
            Xv_aug    = np.column_stack([
                np.ones(len(Xv_scaled), dtype=np.float32),
                Xv_scaled[:, pred_idx],
            ])  # (N_valid, 1+P_gwr)

            delta = np.full(X_flat.shape[0], 0.0, dtype=np.float32)
            delta[valid] = np.einsum("ij,ij->i",
                                     coef_grid[valid].astype(np.float32), Xv_aug)
            y_flat = np.where(np.isnan(y_flat), np.nan, y_flat + delta)
            used_gwr = True

    y_grid = y_flat.reshape(H, W)
    if log_transform:
        y_grid = np.where(np.isnan(y_grid), np.nan,
                          np.expm1(y_grid)).astype(np.float32)
    return y_grid, used_gwr


def _predict_xgb_day_task(date: pd.Timestamp,
                           out_path: Path,
                           grid_dir: Path,
                           raster_daily: list[str],
                           static_predictors: list[str],
                           predictor_order: list[str],
                           xgb_gwr_obj,
                           scaler,
                           k_neighbors: int,
                           skip_existing: bool,
                           boundary_shp: Path | None,
                           log_transform: bool) -> tuple[pd.Timestamp, str, bool]:
    if skip_existing and out_path.exists():
        return date, "skipped", False

    try:
        paths = resolve_paths_xgb(date, grid_dir, raster_daily, static_predictors)
        X, ref_profile = stack_predictors_xgb(date, paths, predictor_order)
    except (FileNotFoundError, KeyError) as exc:
        logger.warning("Skipping %s: %s", date.date(), exc)
        return date, "missing", False

    try:
        y_grid, used_gwr = predict_xgb_gwr_raster_day(
            xgb_gwr_obj, date, X, ref_profile,
            scaler=scaler, k_neighbors=k_neighbors, log_transform=log_transform,
        )
    except Exception as exc:
        logger.error("XGBoost prediction failed for %s: %s", date.date(), exc)
        return date, "error", False

    y_grid = np.clip(y_grid, np.float32(0.0), np.float32(500.0))

    elev_file = paths.static_paths.get("elev")
    land_mask = get_land_mask(
        ref_profile,
        boundary_shp=boundary_shp,
        elev_path=Path(elev_file) if elev_file else None,
    )
    if land_mask is not None:
        y_grid[~land_mask] = np.nan
        y_grid = fill_gaps_in_raster(y_grid, land_mask)

    write_prediction_raster(y_grid, ref_profile, out_path)
    return date, "written", used_gwr


def predict_all_days_xgb_raster(xgb_gwr_obj,
                                  grid_dir: str | Path,
                                  output_dir: str | Path,
                                  daily_predictors: list[str],
                                  static_predictors: list[str],
                                  scaler=None,
                                  boundary_shp: str | Path | None = None,
                                  dates: Optional[Iterable[pd.Timestamp]] = None,
                                  skip_existing: bool = True,
                                  k_neighbors: int = 8,
                                  n_jobs: int = -1,
                                  log_transform: bool = True) -> tuple[list[Path], pd.DataFrame]:
    """Pixel-by-pixel XGBoost-GWR prediction for all available dates.

    Parameters
    ----------
    xgb_gwr_obj      : fitted HybridXGBGWR instance
    grid_dir         : folder with predictor sub-folders (aod/, t2m/, ... elev.tif, pop.tif)
    output_dir       : where to write pm25_<date>.tif files
    daily_predictors : daily predictor names including doy_sin/doy_cos (not rasters)
    static_predictors: static predictor names (single files in grid_dir/)
    scaler           : StandardScaler fitted on training panel predictors
    log_transform    : apply expm1() to convert log1p predictions to µg/m³

    Returns
    -------
    (written_paths, day_log_df)
    """
    import os
    grid_dir   = Path(grid_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # doy_sin/doy_cos are computed from date, not read from rasters
    raster_daily = [p for p in daily_predictors if p not in _TEMPORAL_PREDS]
    predictor_order = xgb_gwr_obj.predictors   # exact training order

    if dates is None:
        dates = discover_dates_xgb(grid_dir, raster_daily)
    else:
        dates = sorted(pd.Timestamp(d) for d in dates)

    _boundary_shp = Path(boundary_shp) if boundary_shp else None
    n_workers = os.cpu_count() if n_jobs < 0 else max(1, n_jobs)
    logger.info("XGBoost raster prediction: %d dates, %d worker threads", len(dates), n_workers)

    tasks = {date: output_dir / f"pm25_{date.strftime('%Y-%m-%d')}.tif" for date in dates}
    written: list[Path] = []
    day_log_rows: list[dict] = []
    n_gwr = n_base = n_skip = 0

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        future_map = {
            executor.submit(
                _predict_xgb_day_task,
                date, out_path, grid_dir, raster_daily, static_predictors,
                predictor_order, xgb_gwr_obj, scaler, k_neighbors, skip_existing,
                _boundary_shp, log_transform,
            ): date
            for date, out_path in tasks.items()
        }
        n_total = len(future_map)
        for i, future in enumerate(as_completed(future_map), start=1):
            try:
                date, status, used_gwr = future.result()
            except Exception as exc:
                logger.error("Day %s failed: %s", future_map[future].date(), exc)
                continue
            day_log_rows.append({"date": date, "status": status, "used_gwr": used_gwr})
            if status == "written":
                written.append(tasks[date])
                n_gwr  += int(used_gwr)
                n_base += int(not used_gwr)
            elif status == "skipped":
                n_skip += 1
            if i % 50 == 0 or i == n_total:
                logger.info("Processed %d / %d days", i, n_total)

    logger.info("XGBoost raster summary: %d written (%d with GWR, %d XGB-only), %d skipped.",
                len(written), n_gwr, n_base, n_skip)
    day_log_df = pd.DataFrame(day_log_rows).sort_values("date").reset_index(drop=True)
    return written, day_log_df


# =====================================================================
# Spatial summary statistics CSV (for paper tables)
# =====================================================================
def compute_spatial_stats_csv(raster_dir: str | Path, output_csv: str | Path,
                               pop_raster_path: str | Path | None = None) -> pd.DataFrame:
    """Compute spatial summary stats for all aggregated rasters.

    Produces mean, std, percentiles, and population-weighted mean (if GPWv4
    pop.tif is provided).  The CSV feeds paper Tables 3/4 (spatial statistics).
    """
    rasterio = _import_rasterio()
    raster_dir = Path(raster_dir)
    output_csv = Path(output_csv)
    files: list[Path] = []
    for pat in ("pm25_annual_*.tif", "pm25_monthly_*.tif",
                "pm25_seasonal_*.tif", "pm25_exceedance_*.tif"):
        files.extend(raster_dir.glob(pat))
    files = sorted(set(files))
    if not files:
        logger.warning("No aggregated rasters in %s", raster_dir)
        return pd.DataFrame()

    _pop_cache: dict[str, np.ndarray | None] = {}

    def _get_pop(ref_profile):
        if pop_raster_path is None:
            return None
        key = f"{ref_profile.get('width')}x{ref_profile.get('height')}"
        if key not in _pop_cache:
            try:
                raw = _read_raster_resampled(Path(pop_raster_path), ref_profile)
                _pop_cache[key] = np.where(np.isnan(raw) | (raw < 0), 0.0, raw).astype(np.float32)
            except Exception as exc:
                logger.warning("Population raster unavailable: %s", exc)
                _pop_cache[key] = None
        return _pop_cache[key]

    def _parse_period(path: Path):
        name = path.stem
        for pat, typ in [(r"pm25_annual_(\d{4})$", "annual"),
                         (r"pm25_monthly_(\d{4}-\d{2})$", "monthly"),
                         (r"pm25_seasonal_(.+)$", "seasonal"),
                         (r"pm25_exceedance_(.+)$", "exceedance")]:
            m = re.search(pat, name)
            if m:
                return typ, m.group(1)
        return None, None

    rows = []
    for f in files:
        ptype, plabel = _parse_period(f)
        if ptype is None:
            continue
        with rasterio.open(f) as src:
            arr = src.read(1, masked=True).astype(np.float32).filled(np.nan)
            ref_profile = src.profile.copy()
        flat = arr.ravel()
        vm = ~np.isnan(flat)
        valid = flat[vm]
        total = int(flat.size)
        n_valid = int(valid.size)
        row: dict = {
            "period_type": ptype,
            "period":      plabel,
            "mean":        float(np.mean(valid))           if n_valid else np.nan,
            "std":         float(np.std(valid))            if n_valid else np.nan,
            "min":         float(np.min(valid))            if n_valid else np.nan,
            "p5":          float(np.percentile(valid,  5)) if n_valid else np.nan,
            "p25":         float(np.percentile(valid, 25)) if n_valid else np.nan,
            "p50":         float(np.percentile(valid, 50)) if n_valid else np.nan,
            "p75":         float(np.percentile(valid, 75)) if n_valid else np.nan,
            "p95":         float(np.percentile(valid, 95)) if n_valid else np.nan,
            "max":         float(np.max(valid))            if n_valid else np.nan,
            "valid_pixels":   n_valid,
            "total_pixels":   total,
            "valid_fraction": n_valid / total if total > 0 else 0.0,
            "pop_weighted_mean": np.nan,
        }
        pop_arr = _get_pop(ref_profile)
        if pop_arr is not None:
            pop_flat = pop_arr.ravel()
            pw = pop_flat[vm]
            psum = float(pw.sum())
            if psum > 0:
                row["pop_weighted_mean"] = float(np.sum(pw * valid) / psum)
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        _order = {"annual": 0, "seasonal": 1, "monthly": 2, "exceedance": 3}
        df["_s"] = df["period_type"].map(_order).fillna(4)
        df = df.sort_values(["_s", "period"]).drop(columns="_s").reset_index(drop=True)
    df.to_csv(output_csv, index=False)
    logger.info("Saved spatial stats for %d rasters → %s", len(df), output_csv.name)
    return df
