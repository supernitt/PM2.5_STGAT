"""PM2.5 ST-GAT + GWR pipeline — northeastern Thailand.

Run with::

    python main.py --config configs/default.yaml

Stages (controlled by --stages, default = preprocess,train,validate):

    preprocess   load + clean + standardise the panel
    train        fit ST-GAT-GWR and benchmarks on full data
    validate     run 10-fold random and site-based CV for every model
    map_raster   generate daily PM2.5 GeoTIFFs → monthly/seasonal/annual
                 aggregates + WHO/NAAQS exceedance maps + spatial stats CSV

Outputs (CSVs, model checkpoints, CV metrics) go to <output_dir>/.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import data_loader, preprocessing, validation, utils
from src.metrics import all_metrics


# ─────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────
_ALL_ALGORITHMS = "stgat_gwr,xgb_gwr,tabnet_gwr,xgboost,tabnet"


def parse_args():
    p = argparse.ArgumentParser(description="PM2.5 ST-GAT pipeline — northeastern Thailand")
    p.add_argument("--config",     default="configs/default.yaml")
    p.add_argument("--stages",     default="preprocess,train,validate")
    p.add_argument("--algorithms", default=_ALL_ALGORITHMS)
    p.add_argument("--log-level",  default="INFO")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────
def _build_gwr(cfg: dict, predictors: list[str], n_jobs: int):
    from src.gwr_model import GWRStage2
    cols     = cfg["columns"]
    gwr_cfg  = cfg["gwr"]
    gwr_pred = [p for p in gwr_cfg.get("predictors", ["aod"]) if p in predictors]
    if not gwr_pred:
        gwr_pred = ["aod"] if "aod" in predictors else predictors[:1]
    return GWRStage2(
        predictors=gwr_pred,
        lat_col=cols["lat"], lon_col=cols["lon"],
        kernel=gwr_cfg["kernel"],
        adaptive=gwr_cfg["adaptive"],
        bw_search=gwr_cfg["bw_search"],
        morans_alpha=gwr_cfg["morans_alpha"],
        min_stations_per_day=gwr_cfg["min_stations_per_day"],
        n_jobs=n_jobs,
        bw_cache={},
    )


def _build_stgat(cfg: dict, predictors: list[str],
                 tuned_stgat_params: dict | None = None) -> "STGATModel":
    from src.stgat_model import STGATModel
    cols = cfg["columns"]
    model_cfg = {**cfg["model"], **(tuned_stgat_params or {})}
    return STGATModel(
        predictors=predictors,
        target=cols["target"],
        station_col=cols["station_id"],
        date_col=cols["date"],
        lat_col=cols["lat"],
        lon_col=cols["lon"],
        graph_cfg=cfg["graph"],
        model_cfg=model_cfg,
    )


def _build_stgat_gwr(cfg: dict, predictors: list[str], n_jobs: int,
                     tuned_stgat_params: dict | None = None):
    from src.hybrid_model import HybridSTGATGWR
    cols = cfg["columns"]
    return HybridSTGATGWR(
        stgat=_build_stgat(cfg, predictors, tuned_stgat_params),
        gwr=_build_gwr(cfg, predictors, n_jobs),
        target=cols["target"],
        predictors=predictors,
        station_id=cols["station_id"],
        date_col=cols["date"],
    )


def _build_xgb_gwr(cfg: dict, predictors: list[str], xgb_params: dict, n_jobs: int):
    from src.benchmarks import HybridXGBGWR
    cols = cfg["columns"]
    return HybridXGBGWR(
        xgb_params=xgb_params,
        gwr=_build_gwr(cfg, predictors, n_jobs),
        target=cols["target"],
        predictors=predictors,
        station_id=cols["station_id"],
        date_col=cols["date"],
    )


def _build_tabnet_gwr(cfg: dict, predictors: list[str], tn_params: dict, n_jobs: int):
    from src.benchmarks import HybridTabNetGWR
    cols = cfg["columns"]
    return HybridTabNetGWR(
        tabnet_params=tn_params,
        gwr=_build_gwr(cfg, predictors, n_jobs),
        target=cols["target"],
        predictors=predictors,
        station_id=cols["station_id"],
        date_col=cols["date"],
    )


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────
def main():
    args       = parse_args()
    cfg        = utils.load_config(args.config)
    output_dir = utils.ensure_dir(cfg["paths"]["output_dir"])
    logger     = utils.setup_logger(output_dir / "run.log",
                                    level=getattr(logging, args.log_level))
    utils.set_global_seed(cfg["validation"]["random_seed"])

    _t0_pipeline = time.time()

    def _elapsed() -> str:
        s = int(time.time() - _t0_pipeline)
        h, m = divmod(s, 3600); m, s = divmod(m, 60)
        return f"{h:02d}h {m:02d}m {s:02d}s"

    def _banner(msg: str):
        logger.info("")
        logger.info("=" * 60)
        logger.info("  %s", msg)
        logger.info("  Elapsed: %s", _elapsed())
        logger.info("=" * 60)

    stages     = {s.strip() for s in args.stages.split(",")}
    algorithms = {a.strip().lower() for a in args.algorithms.split(",")}
    n_jobs     = cfg.get("compute", {}).get("n_jobs", -1)
    # GPU-bound work (TabNet) must not be parallelised at the CPU n_jobs
    # count: each parallel worker opens its own CUDA context on the same
    # card, so this stays small and independent of the CPU thread count.
    gpu_jobs   = cfg.get("compute", {}).get("gpu_parallel_jobs", 3)

    logger.info("Stages    : %s", sorted(stages))
    logger.info("Algorithms: %s", sorted(algorithms))
    logger.info("n_jobs    : %s (CPU)  |  gpu_parallel_jobs: %s (GPU)", n_jobs, gpu_jobs)

    cols = cfg["columns"]
    target = cols["target"]

    # ─────────────────────────────────────────────────────────────────
    # PREPROCESS
    # ─────────────────────────────────────────────────────────────────
    _banner("STAGE: preprocess")

    df = data_loader.load_panel(
        cfg["paths"]["panel_file"],
        cols,
        study_area=cfg.get("study_area"),
    )
    predictors = data_loader.assemble_predictors(cols)

    # TROPOMI forward-fill
    pre_cfg = cfg["preprocessing"]
    tropomi_cols = cols.get("tropomi", [])
    if tropomi_cols:
        df = preprocessing.forward_fill_tropomi(
            df, tropomi_cols,
            station_col=cols["station_id"], date_col=cols["date"],
            limit=pre_cfg.get("tropomi_fill_limit", 3),
        )

    # Savitzky-Golay smoothing
    df = preprocessing.smooth_predictors(
        df, predictors=predictors,
        station_id=cols["station_id"], date_col=cols["date"],
        window_length=pre_cfg["savgol_window"],
        polyorder=pre_cfg["savgol_polyorder"],
        static_predictors=pre_cfg.get("static_predictors", []),
    )

    # Drop rows with missing PM2.5
    df = preprocessing.filter_missing(
        df, target=target, aod=cols["aod"],
        drop_target=pre_cfg["drop_missing_target"],
        drop_aod=pre_cfg.get("drop_missing_aod", False),
    )

    predictors = preprocessing.drop_all_nan_predictors(df, predictors)

    # Log1p transform of PM2.5 target — stabilises high-concentration fire episodes
    log_transform = pre_cfg.get("log_transform_pm25", False)
    inverse_fn = None
    if log_transform:
        df = preprocessing.log_transform_target(df, target)
        inverse_fn = np.expm1
        logger.info("Applied log1p transform to target '%s'; "
                    "metrics will be reported on original µg/m³ scale.", target)

    # VIF check (informational)
    vif = preprocessing.compute_vif(df, predictors)
    vif.to_csv(output_dir / "vif.csv", index=False)
    logger.info("VIF:\n%s", vif.to_string(index=False))

    # Standardise
    scaler = None
    if pre_cfg["standardize_predictors"]:
        df, scaler = preprocessing.standardize(df, predictors)
        with open(output_dir / "scaler.pkl", "wb") as f:
            pickle.dump({"scaler": scaler, "predictors": predictors}, f)

    logger.info("Panel ready: %d rows, %d stations, %d predictors",
                len(df), df[cols["station_id"]].nunique(), len(predictors))

    if "preprocess" in stages and stages == {"preprocess"}:
        df.to_parquet(output_dir / "preprocessed_panel.parquet", index=False)
        _banner(f"Preprocess done — {_elapsed()}")
        return

    # ─────────────────────────────────────────────────────────────────
    # TRAIN
    # ─────────────────────────────────────────────────────────────────
    fitted_models: dict = {}
    fitted_stgat_gwr = None   # set during train; loaded from disk in map_raster
    tuned_xgb_params   = None
    tuned_tn_params    = None
    tuned_stgat_params = None
    tuned_params_file  = output_dir / "tuned_params.json"

    if "train" in stages:
        _banner("STAGE: train — full-data model fitting")
        X_full = df[predictors].to_numpy()
        y_full = df[target].to_numpy()

        # ── XGBoost tuning (shared for standalone + hybrid) ────────────
        if ("xgboost" in algorithms or "xgb_gwr" in algorithms):
            from src.benchmarks import tune_xgb, XGBModel
            _banner("Tuning XGBoost")
            tuned_xgb_params = tune_xgb(
                X_full, y_full, cfg["benchmarks"]["xgboost"],
                n_splits=cfg["validation"]["random_kfold"],
                seed=cfg["validation"]["random_seed"],
                n_jobs=n_jobs,
            )
            logger.info("XGB best params: %s", tuned_xgb_params)

        # ── Standalone XGBoost ─────────────────────────────────────────
        if "xgboost" in algorithms and tuned_xgb_params:
            from src.benchmarks import XGBModel
            _banner("Fitting XGBoost")
            fitted_models["XGBoost"] = XGBModel(**tuned_xgb_params).fit(X_full, y_full)
            with open(output_dir / "xgb_model.pkl", "wb") as f:
                pickle.dump(fitted_models["XGBoost"], f)

        # ── TabNet tuning ──────────────────────────────────────────────
        if "tabnet" in algorithms or "tabnet_gwr" in algorithms:
            from src.benchmarks import tune_tabnet
            _banner("Tuning TabNet")
            tuned_tn_params = tune_tabnet(
                X_full, y_full, cfg["benchmarks"]["tabnet"],
                n_splits=3,
                seed=cfg["validation"]["random_seed"],
                n_jobs=gpu_jobs,
            )
            logger.info("TabNet best params: %s", tuned_tn_params)

        # ── Standalone TabNet ──────────────────────────────────────────
        if "tabnet" in algorithms and tuned_tn_params:
            from src.benchmarks import TabNetModel
            _banner("Fitting TabNet")
            fitted_models["TabNet"] = TabNetModel(**tuned_tn_params).fit(X_full, y_full)
            with open(output_dir / "tabnet_model.pkl", "wb") as f:
                pickle.dump(fitted_models["TabNet"], f)

        # ── XGBoost-GWR ────────────────────────────────────────────────
        if "xgb_gwr" in algorithms and tuned_xgb_params:
            _banner("Fitting Hybrid XGBoost-GWR")
            _t = time.time()
            model = _build_xgb_gwr(cfg, predictors, tuned_xgb_params, n_jobs)
            model.fit(df)
            fitted_models["XGBoost_GWR"] = model
            logger.info("XGBoost-GWR done (%.1f min)", (time.time() - _t) / 60)
            with open(output_dir / "xgb_gwr_model.pkl", "wb") as f:
                pickle.dump(model, f)

        # ── TabNet-GWR ─────────────────────────────────────────────────
        if "tabnet_gwr" in algorithms and tuned_tn_params:
            _banner("Fitting Hybrid TabNet-GWR")
            _t = time.time()
            model = _build_tabnet_gwr(cfg, predictors, tuned_tn_params, n_jobs)
            model.fit(df)
            fitted_models["TabNet_GWR"] = model
            logger.info("TabNet-GWR done (%.1f min)", (time.time() - _t) / 60)
            with open(output_dir / "tabnet_gwr_model.pkl", "wb") as f:
                pickle.dump(model, f)

        # ── ST-GAT tuning ────────────────────────────────────────────────
        if "stgat_gwr" in algorithms and "stgat" in cfg.get("benchmarks", {}):
            from src.stgat_model import tune_stgat
            _banner("Tuning ST-GAT")
            tuned_stgat_params = tune_stgat(
                df, predictors, target,
                cols["station_id"], cols["date"], cols["lat"], cols["lon"],
                graph_cfg=cfg["graph"], base_model_cfg=cfg["model"],
                grid=cfg["benchmarks"]["stgat"],
                seed=cfg["validation"]["random_seed"],
                n_jobs=gpu_jobs,
                val_station_frac=cfg["benchmarks"]["stgat"].get("val_station_frac", 0.2),
            )
            logger.info("ST-GAT best params: %s", tuned_stgat_params)

        # ── ST-GAT-GWR (primary model) ─────────────────────────────────
        if "stgat_gwr" in algorithms:
            _banner("Fitting ST-GAT-GWR  [PRIMARY MODEL]")
            _t = time.time()
            model = _build_stgat_gwr(cfg, predictors, n_jobs, tuned_stgat_params)
            model.fit(df)
            fitted_models["STGAT_GWR"] = model
            fitted_stgat_gwr = model
            logger.info("ST-GAT-GWR done (%.1f min)", (time.time() - _t) / 60)
            with open(output_dir / "stgat_gwr_model.pkl", "wb") as f:
                pickle.dump(model, f)

        # Persist tuned hyperparameters so `--stages validate` can be re-run
        # on its own later (e.g. after a bugfix to CV/predict logic) without
        # repeating the tuning + full-data fits above, which dominate runtime.
        with open(tuned_params_file, "w") as f:
            json.dump({
                "xgboost": tuned_xgb_params,
                "tabnet": tuned_tn_params,
                "stgat": tuned_stgat_params,
            }, f, indent=2)
        logger.info("Saved tuned hyperparameters to %s", tuned_params_file)

        # ── In-sample metrics ──────────────────────────────────────────
        insample_rows = []
        for name, m in fitted_models.items():
            try:
                if hasattr(m, "predict"):
                    # Two-stage models with DataFrame predict
                    if hasattr(getattr(m, "stgat", None), "predict") or \
                       hasattr(getattr(m, "tabnet", None), "predict") or \
                       hasattr(getattr(m, "xgb", None), "predict"):
                        y_hat = m.predict(df)
                    else:
                        y_hat = m.predict(X_full)
                else:
                    continue
                mask = ~np.isnan(y_hat) & ~np.isnan(y_full)
                yt = inverse_fn(y_full[mask]) if inverse_fn else y_full[mask]
                yp = np.clip(inverse_fn(y_hat[mask]), 0, None) if inverse_fn else y_hat[mask]
                insample_rows.append({"model": name, "split": "train",
                                      **all_metrics(yt, yp)})
            except Exception as e:
                logger.warning("In-sample metrics failed for %s: %s", name, e)
        if insample_rows:
            pd.DataFrame(insample_rows).to_csv(
                output_dir / "insample_metrics.csv", index=False)
            logger.info("In-sample metrics:\n%s",
                        pd.DataFrame(insample_rows).to_string(index=False))

    # ─────────────────────────────────────────────────────────────────
    # VALIDATE
    # ─────────────────────────────────────────────────────────────────
    if "validate" in stages:
        _banner("STAGE: validate — cross-validation")

        # If validate is run without train (e.g. re-running CV after a fix
        # to prediction/CV logic that doesn't change tuning), reload the
        # hyperparameters tuned by a prior `train` run instead of silently
        # skipping every benchmark for lack of tuned_*_params.
        if "train" not in stages:
            if tuned_params_file.exists():
                with open(tuned_params_file) as f:
                    saved = json.load(f)
                tuned_xgb_params   = saved.get("xgboost")
                tuned_tn_params    = saved.get("tabnet")
                tuned_stgat_params = saved.get("stgat")
                logger.info("Loaded tuned hyperparameters from %s: %s",
                           tuned_params_file, saved)
            else:
                logger.warning(
                    "'validate' requested without 'train' and no %s found — "
                    "benchmarks needing tuned_*_params will be skipped.",
                    tuned_params_file,
                )

        random_splits = validation.random_kfold_indices(
            n=len(df),
            n_splits=cfg["validation"]["random_kfold"],
            seed=cfg["validation"]["random_seed"],
        )
        site_splits = validation.site_kfold_indices(
            stations=df[cols["station_id"]].to_numpy(),
            n_splits=cfg["validation"]["site_kfold"],
            seed=cfg["validation"]["random_seed"],
        )

        all_overall: list[pd.DataFrame] = []
        all_strat:   list[pd.DataFrame] = []
        all_preds:   list[pd.DataFrame] = []

        # ── Benchmark CV (sklearn-style) ────────────────────────────────
        bench_specs: list[tuple[str, object]] = []

        if "xgboost" in algorithms and tuned_xgb_params:
            from src.benchmarks import XGBModel
            # run_cv trains one XGBModel per fold concurrently (up to
            # n_jobs folds at once). Each XGBModel defaults to n_jobs=-1
            # internally, so left unchanged, `concurrent_folds` processes
            # would each also claim every CPU thread. Divide the thread
            # budget across the folds that actually run at once instead.
            n_cpu = os.cpu_count() or 1
            n_folds = max(cfg["validation"]["random_kfold"],
                          cfg["validation"]["site_kfold"])
            concurrent_folds = n_folds if n_jobs in (-1, 0) else max(1, min(n_jobs, n_folds))
            xgb_inner_n_jobs = max(1, n_cpu // concurrent_folds)
            bench_specs.append(("XGBoost",
                                 lambda: XGBModel(**tuned_xgb_params,
                                                  n_jobs=xgb_inner_n_jobs)))

        if "tabnet" in algorithms and tuned_tn_params:
            from src.benchmarks import TabNetModel
            bench_specs.append(("TabNet",
                                 lambda: TabNetModel(**tuned_tn_params)))

        for name, factory in bench_specs:
            def _train(tr_df, _f=factory):
                m = _f()
                m.fit(tr_df[predictors].to_numpy(), tr_df[target].to_numpy())
                return m
            def _predict(m, te_df):
                return m.predict(te_df[predictors].to_numpy())

            # TabNet CV folds each open their own CUDA context, so they must
            # use the small GPU-safe cap; XGBoost is CPU-only and can use
            # the full CPU thread count.
            cv_n_jobs = gpu_jobs if name == "TabNet" else n_jobs

            for splits, scheme in [(random_splits, "random_10fold"),
                                   (site_splits,   "site_based")]:
                _banner(f"CV  {name}  |  {scheme}")
                o, s, p = validation.run_cv(
                    df, splits, _train, _predict,
                    target_col=target, scheme_name=scheme,
                    model_name=name, n_jobs=cv_n_jobs,
                    inverse_fn=inverse_fn,
                )
                all_overall.append(o); all_strat.append(s); all_preds.append(p)

        # ── Two-stage hybrid CV ─────────────────────────────────────────
        hybrid_specs: list[tuple[str, object]] = []

        if "xgb_gwr" in algorithms and tuned_xgb_params:
            hybrid_specs.append(("XGBoost_GWR",
                                  lambda: _build_xgb_gwr(cfg, predictors,
                                                          tuned_xgb_params, n_jobs)))
        if "tabnet_gwr" in algorithms and tuned_tn_params:
            hybrid_specs.append(("TabNet_GWR",
                                  lambda: _build_tabnet_gwr(cfg, predictors,
                                                             tuned_tn_params, n_jobs)))
        if "stgat_gwr" in algorithms:
            hybrid_specs.append(("STGAT_GWR",
                                  lambda: _build_stgat_gwr(cfg, predictors, n_jobs,
                                                           tuned_stgat_params)))

        for name, factory in hybrid_specs:
            def _train_h(tr_df, _f=factory):
                return _f().fit(tr_df)
            def _predict_h(m, te_df):
                return m.predict(te_df)

            for splits, scheme in [(random_splits, "random_10fold"),
                                   (site_splits,   "site_based")]:
                _banner(f"CV  {name}  |  {scheme}")
                o, s, p = validation.run_cv(
                    df, splits, _train_h, _predict_h,
                    target_col=target, scheme_name=scheme,
                    model_name=name, n_jobs=1,  # GWR parallelises internally
                    inverse_fn=inverse_fn,
                )
                all_overall.append(o); all_strat.append(s); all_preds.append(p)

        # ── Save CV results ─────────────────────────────────────────────
        if all_overall:
            overall_df = pd.concat(all_overall, ignore_index=True)
            overall_df.to_csv(output_dir / "cv_overall.csv", index=False)
            logger.info("CV overall metrics:\n%s", overall_df.to_string(index=False))

        if all_strat:
            strat_df = pd.concat(all_strat, ignore_index=True)
            if not strat_df.empty:
                strat_df.to_csv(output_dir / "cv_stratified.csv", index=False)

        if all_preds:
            preds_df = pd.concat([p for p in all_preds if not p.empty],
                                  ignore_index=True)
            preds_df.to_csv(output_dir / "cv_predictions.csv", index=False)
            logger.info("CV predictions saved (%d rows)", len(preds_df))

    # ─────────────────────────────────────────────────────────────────
    # MAP_RASTER — generate daily PM2.5 GeoTIFFs for the Isan grid
    # ─────────────────────────────────────────────────────────────────
    if "map_raster" in stages:
        from src import raster_prediction

        rcfg = cfg.get("raster_mapping", {})
        if not rcfg.get("enable", True):
            logger.info("raster_mapping.enable = false — skipping map_raster stage.")
        else:
            _banner("STAGE: map_raster — generating daily PM2.5 surfaces")

            model_kind = rcfg.get("model_kind", "stgat_gwr")
            boundary_shp = rcfg.get("boundary_shp")

            # ── Load scaler (used by both xgb_gwr and stgat_gwr paths) ──────
            scaler_obj = None
            scaler_path = output_dir / "scaler.pkl"
            if cfg["preprocessing"]["standardize_predictors"] and scaler_path.exists():
                with open(scaler_path, "rb") as f:
                    scaler_bundle = pickle.load(f)
                scaler_obj = scaler_bundle["scaler"]

            if model_kind == "xgb_gwr":
                # ── Pixel-by-pixel XGBoost-GWR prediction ───────────────────
                xgb_pkl = output_dir / "xgb_gwr_model.pkl"
                if not xgb_pkl.exists():
                    raise FileNotFoundError(
                        f"{xgb_pkl.name} not found — run --stages train first."
                    )
                with open(xgb_pkl, "rb") as f:
                    xgb_gwr_model = pickle.load(f)
                logger.info("Loaded fitted XGBoost_GWR from %s", xgb_pkl.name)

                written, day_log = raster_prediction.predict_all_days_xgb_raster(
                    xgb_gwr_obj=xgb_gwr_model,
                    grid_dir=rcfg["grid_dir"],
                    output_dir=rcfg["output_dir"],
                    daily_predictors=rcfg.get("daily_predictors", [
                        "aod", "no2", "so2", "o3", "co", "hcho",
                        "t2m", "rh", "ws", "blh", "prec", "ssr", "sp",
                        "frp", "ndvi", "doy_sin", "doy_cos",
                    ]),
                    static_predictors=rcfg.get("static_predictors", ["elev", "pop"]),
                    scaler=scaler_obj,
                    boundary_shp=boundary_shp,
                    skip_existing=rcfg.get("skip_existing", True),
                    k_neighbors=rcfg.get("k_neighbors_idw", 8),
                    n_jobs=n_jobs,
                    log_transform=cfg["preprocessing"].get("log_transform_pm25", True),
                )

            else:
                # ── TPS interpolation of ST-GAT station predictions ──────────
                if fitted_stgat_gwr is None:
                    model_pkl = output_dir / "stgat_gwr_model.pkl"
                    if not model_pkl.exists():
                        raise FileNotFoundError(
                            f"{model_pkl.name} not found — run --stages train first."
                        )
                    with open(model_pkl, "rb") as f:
                        fitted_stgat_gwr = pickle.load(f)
                    logger.info("Loaded fitted STGAT_GWR from %s", model_pkl.name)

                # Re-standardise panel for ST-GAT sequence input
                pred_panel = df
                if scaler_obj is not None:
                    std_preds  = scaler_bundle["predictors"]
                    pred_panel = df.copy()
                    pred_panel[std_preds] = scaler_obj.transform(df[std_preds])

                written, day_log = raster_prediction.predict_all_days_raster(
                    hybrid_obj=fitted_stgat_gwr,
                    panel_df=pred_panel,
                    grid_dir=rcfg["grid_dir"],
                    output_dir=rcfg["output_dir"],
                    gwr_predictors=rcfg.get("gwr_predictors", ["aod", "co"]),
                    static_predictors=rcfg.get("static_predictors", ["elev", "pop"]),
                    cols=cols,
                    boundary_shp=boundary_shp,
                    skip_existing=rcfg.get("skip_existing", True),
                    k_neighbors=rcfg.get("k_neighbors_idw", 8),
                    n_jobs=n_jobs,
                    scaler=scaler_obj,
                    scaler_predictors=scaler_bundle["predictors"] if scaler_obj is not None else None,
                    log_transform=cfg["preprocessing"].get("log_transform_pm25", True),
                )

            if not day_log.empty:
                day_log.to_csv(output_dir / "raster_prediction_log.csv", index=False)
                logger.info("Day log saved (%d entries).", len(day_log))

            # Aggregate daily → monthly / seasonal / annual
            _elev_path = Path(rcfg["grid_dir"]) / "elev.tif"
            land_mask_path = _elev_path if _elev_path.exists() else None

            agg_cfg = rcfg.get("aggregate", {})
            if agg_cfg.get("enable", True):
                _banner("Raster aggregation — monthly / seasonal / annual means")
                raster_prediction.aggregate_daily_rasters(
                    daily_dir=rcfg["output_dir"],
                    output_dir=rcfg["output_dir"],
                    min_valid_days_per_month=agg_cfg.get("min_valid_days_per_month", 7),
                    save_monthly=agg_cfg.get("save_monthly", True),
                    save_seasonal=agg_cfg.get("save_seasonal", True),
                    boundary_shp=boundary_shp,
                    land_mask_path=land_mask_path,
                )
                raster_prediction.aggregate_annual_rasters(
                    daily_dir=rcfg["output_dir"],
                    output_dir=rcfg["output_dir"],
                    min_valid_days_per_year=agg_cfg.get("min_valid_days_per_year", 180),
                    boundary_shp=boundary_shp,
                    land_mask_path=land_mask_path,
                )

            # Exceedance maps + spatial statistics CSV
            _banner("Raster outputs — WHO/NAAQS exceedance maps + spatial stats")
            raster_prediction.compute_exceedance_fraction_maps(
                daily_dir=rcfg["output_dir"],
                output_dir=rcfg["output_dir"],
            )
            _pop_raster = Path(rcfg["grid_dir"]) / "pop.tif"
            raster_prediction.compute_spatial_stats_csv(
                raster_dir=rcfg["output_dir"],
                output_csv=output_dir / "pm25_spatial_stats.csv",
                pop_raster_path=_pop_raster if _pop_raster.exists() else None,
            )

    _banner(f"Pipeline finished — total time: {_elapsed()}")
    logger.info("Outputs written to: %s", output_dir)


if __name__ == "__main__":
    main()
