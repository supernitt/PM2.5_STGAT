#!/usr/bin/env python3
"""
generate_manuscript_figures.py

Regenerate every figure used in the manuscript from the pipeline's own
output files (Methods pipeline diagram and study-area map included).
Nothing here is hand-tuned mock data — each figure reads directly from
outputs/ (CV predictions, spatial stats, the prediction rasters) or from
the project's own station/boundary files, so re-running this script after
a pipeline rerun (e.g. a bugfix, a retrain, a new study period) regenerates
figures that are automatically consistent with the new numbers.

Figures produced (numbered to match their position in manuscript.tex)
-----------------------------------------------------------------------
  Figure1.png  Pipeline flowchart, colour-coded by stage      <- drawn from scratch
  Figure2.png  Study area: regional context + station map     <- boundary_shp, station_csv,
                                                                  countries_shp, cv_predictions.csv
  Figure3.png  Pooled R2 / RMSE dumbbell plot, random 10-fold
               vs. site-based (visualises Table tab:cv)       <- cv_overall.csv
  Figure4.png  Observed-vs-predicted hexbin scatter,
               site-based CV, all 5 models                    <- cv_predictions.csv
  Figure5.png  Site-based R2 by season, annotated heatmap
               (visualises Table tab:seasonal)                 <- cv_stratified.csv
  Figure6.png  Region-wide monthly mean PM2.5 trend,
               2023-2025, with WHO/Thai guideline lines        <- pm25_spatial_stats.csv
  Figure7.png  WHO / Thai 24-hour exceedance maps              <- pm25_exceedance_*.tif
  Figure8.png  Annual mean PM2.5 maps, 2023-2025               <- pm25_annual_*.tif

Figure1 and Figure2 only need the project's static input files (station
registry, province and country boundaries) and can be regenerated any time.
Figures 3-5 need `--stages validate` to have produced cv_overall.csv,
cv_predictions.csv, and cv_stratified.csv; Figures 2 (station list) and 6-8
need the `map_raster` stage to have run.

Usage
-----
    python scripts/generate_manuscript_figures.py
    python scripts/generate_manuscript_figures.py --figures cv,scatter
    python scripts/generate_manuscript_figures.py --dpi 600

All figures are saved at --dpi (default 500, i.e. above the 400 dpi minimum
the target journal requires) as PNG.

Font
----
manuscript.tex compiles with the MDPI class (Definitions/mdpi), whose
preamble comment lists `mathpazo` among the packages it loads — that is the
Palatino text/math font MDPI's own template typesets the body text in. No
system here ships actual Palatino, so `_apply_mdpi_style()` below asks
Matplotlib for Palatino first and lets it fall back through a chain of the
next-closest metric/visual matches (Palatino Linotype, URW Palladio,
Book Antiqua, PT Serif, Noto Serif) down to whatever serif is installed.
On a machine that does have Palatino/Palatino Linotype (e.g. a full MDPI
LaTeX install, or macOS), figures will render in the exact font the
manuscript body text uses; everywhere else they still render in a serif
face consistent with the journal's style rather than Matplotlib's sans-serif
default.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")


def _apply_mdpi_style() -> None:
    """Configure Matplotlib to typeset figure text in the same font family
    (Palatino, via mathpazo) as the MDPI manuscript body text, with graceful
    fallback to the closest available serif face."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [
            "Palatino", "Palatino Linotype", "URW Palladio L",
            "Book Antiqua", "PT Serif", "Noto Serif", "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",  # closest bundled serif math font to Pazo Math
        "axes.unicode_minus": False,
    })

logger = logging.getLogger("generate_manuscript_figures")

MODEL_ORDER = ["XGBoost", "TabNet", "XGBoost_GWR", "TabNet_GWR", "STGAT_GWR"]
MODEL_LABELS = ["XGBoost", "TabNet", "XGBoost-GWR", "TabNet-GWR", "ST-GAT-GWR"]
SEASON_ORDER = ["cool_dry", "hot_dry", "wet_monsoon"]
SEASON_LABELS = ["Cool-dry", "Hot-dry", "Wet monsoon"]
PALETTE = ["#7570b3", "#e7298a", "#66a5ad", "#e6ab02", "#d95f02"]


# ─────────────────────────────────────────────────────────────────────
# Figure 1 — pipeline flowchart
# ─────────────────────────────────────────────────────────────────────
def make_flowchart(figs_dir: Path, dpi: int) -> None:
    """Redraw the pipeline flowchart as coloured, stage-grouped boxes
    instead of uniform black-and-white rectangles, fix the station count
    (20, not the stale 28) and the run-on predictor list in the original
    export, and add the mapping stage that produces Figures 6-8, which the
    original diagram stopped short of."""
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

    # stage colour key, reused consistently for every box in that stage
    C_DATA   = "#a6cee3"  # inputs
    C_PREP   = "#e0e0e0"  # preprocessing / merge
    C_GRAPH  = "#cab2d6"  # graph construction
    C_STAGE1 = "#66a5ad"  # ST-GAT (matches the teal used for "random 10-fold"/model colour elsewhere)
    C_DECIDE = "#fff2ae"  # Moran's I decision
    C_STAGE2 = "#fdb462"  # GWR correction (matches the orange accent used elsewhere)
    C_BENCH  = "#f0f0f0"  # benchmark models
    C_OUT    = "#b3de69"  # validation / mapping outputs
    C_PRIMARY_EDGE = "#b15928"  # heavier border marking the primary-model path

    fig, ax = plt.subplots(figsize=(9.5, 13.5))
    ax.set_xlim(-2.0, 10)
    ax.set_ylim(0, 30)
    ax.axis("off")

    def box(cx, cy, w, h, text, color, fontsize=8.2, edge="#555555", lw=1.1,
            boxstyle="round,pad=0.02,rounding_size=0.12"):
        p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=boxstyle,
                            facecolor=color, edgecolor=edge, linewidth=lw, zorder=2)
        ax.add_patch(p)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize,
                 zorder=3, linespacing=1.35)
        return (cx, cy, w, h)

    def diamond(cx, cy, w, h, text, color, fontsize=8.0):
        pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="#555555",
                              linewidth=1.1, zorder=2))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, zorder=3, linespacing=1.3)
        return (cx, cy, w, h)

    def arrow(b1, b2, start_edge="bottom", end_edge="top", color="#555555", lw=1.2,
              connectionstyle="arc3,rad=0.0", text=None):
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        edge_pt = {"bottom": (x1, y1 - h1 / 2), "top": (x1, y1 + h1 / 2),
                    "left": (x1 - w1 / 2, y1), "right": (x1 + w1 / 2, y1)}
        edge_pt2 = {"bottom": (x2, y2 - h2 / 2), "top": (x2, y2 + h2 / 2),
                     "left": (x2 - w2 / 2, y2), "right": (x2 + w2 / 2, y2)}
        p1 = edge_pt[start_edge]
        p2 = edge_pt2[end_edge]
        a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11,
                              color=color, lw=lw, connectionstyle=connectionstyle, zorder=1)
        ax.add_patch(a)
        if text:
            mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
            ax.text(mx + 0.15, my, text, fontsize=7.3, ha="left", va="center", zorder=3)

    # ---- data inputs -----------------------------------------------------
    b_pcd = box(2.9, 28.4, 4.0, 1.7,
                "Air4Thai / PCD network\n103 nationwide stations\nDaily PM$_{2.5}$, 20 retained for Isan",
                C_DATA)
    b_gee = box(7.3, 28.1, 4.3, 2.3,
                "Google Earth Engine\nMODIS AOD  •  5 TROPOMI gases\nERA5-Land meteorology (×7)\nVIIRS FRP  •  NDVI\nElevation  •  population density",
                C_DATA, fontsize=7.6)

    b_merge = box(5.1, 25.7, 5.4, 1.1, "Merge -> station-day panel\n(20 stations × 1096 days)", C_PREP)
    arrow(b_pcd, b_merge, "bottom", "top", connectionstyle="arc3,rad=-0.15")
    arrow(b_gee, b_merge, "bottom", "top", connectionstyle="arc3,rad=0.15")

    b_prep = box(5.1, 23.7, 6.4, 1.5,
                 "Preprocessing: TROPOMI gap-fill -> Savitzky-Golay\nsmoothing -> VIF screening -> log$_1$$_p$ transform -> standardisation",
                 C_PREP, fontsize=7.6)
    arrow(b_merge, b_prep)

    # ---- split: primary model path (left) vs. benchmarks (right) --------
    b_graph = box(2.9, 21.6, 4.4, 1.3, "Wind + distance graph\n(daily adjacency matrix)", C_GRAPH)
    arrow(b_prep, b_graph, "bottom", "top", connectionstyle="arc3,rad=-0.1")

    b_bench = box(7.9, 21.3, 3.6, 1.9,
                  "Benchmarks\nXGBoost • TabNet\nXGBoost-GWR\nTabNet-GWR",
                  C_BENCH)
    arrow(b_prep, b_bench, "bottom", "top", connectionstyle="arc3,rad=0.15")

    b_s1 = box(2.9, 19.5, 4.4, 1.5, "Stage 1: ST-GAT\nGRU temporal encoder +\n3-layer graph attention", C_STAGE1,
               edge=C_PRIMARY_EDGE, lw=1.8)
    arrow(b_graph, b_s1, lw=1.6)

    b_resid = box(2.9, 17.7, 3.6, 1.0, "Stage-1 residuals", C_PREP)
    arrow(b_s1, b_resid, lw=1.6)

    b_decide = diamond(2.9, 15.7, 3.6, 1.9, "Moran's $I$\nsignificant?\n($p<0.05$)", C_DECIDE)
    arrow(b_resid, b_decide, lw=1.6)

    b_gwr = box(1.55, 13.4, 3.1, 1.5, "Stage 2: GWR\nAICc bandwidth\nAOD + CO", C_STAGE2,
                edge=C_PRIMARY_EDGE, lw=1.8)
    arrow(b_decide, b_gwr, "left", "top", connectionstyle="arc3,rad=0.15", text="yes", lw=1.6)

    b_s1pred = box(4.7, 13.4, 2.7, 1.1, "Stage-1\nprediction", C_PREP)
    arrow(b_decide, b_s1pred, "right", "top", connectionstyle="arc3,rad=-0.15", text="no")

    b_primary = box(2.9, 11.3, 5.6, 1.2, "ST-GAT-GWR prediction  (primary model)", C_STAGE1,
                     edge=C_PRIMARY_EDGE, lw=1.9, fontsize=8.6)
    arrow(b_gwr, b_primary, "bottom", "top", connectionstyle="arc3,rad=-0.12", lw=1.6)
    arrow(b_s1pred, b_primary, "bottom", "top", connectionstyle="arc3,rad=0.12", lw=1.6)

    # benchmarks rejoin above validation
    b_cv = box(5.1, 9.2, 7.2, 1.3, "Cross-validation\nrandom 10-fold  +  site-based 10-fold", C_OUT, fontsize=8.4)
    arrow(b_primary, b_cv, "bottom", "top", connectionstyle="arc3,rad=0.12", lw=1.6)
    arrow(b_bench, b_cv, "bottom", "top", connectionstyle="arc3,rad=-0.25")

    b_metrics = box(5.1, 7.2, 6.4, 1.1, "$R^2$, RMSE, MAE, MB — pooled and per season", C_OUT, fontsize=8.4)
    arrow(b_cv, b_metrics)

    b_map = box(5.1, 5.0, 7.4, 1.9,
                "Spatial mapping (ST-GAT-GWR only)\nTPS interpolation of station predictions\n+ IDW-interpolated GWR pixel correction",
                C_STAGE2, edge=C_PRIMARY_EDGE, lw=1.8, fontsize=8.0)
    arrow(b_primary, b_map, "left", "left", connectionstyle="arc3,rad=0.4", lw=1.6)

    b_products = box(5.1, 2.7, 7.6, 1.5,
                      "Daily 1 km surfaces -> monthly / seasonal / annual means,\nWHO & Thai exceedance maps, province statistics",
                      C_OUT, fontsize=8.0)
    arrow(b_map, b_products)

    # ---- legend -----------------------------------------------------------
    legend_items = [
        ("Data input", C_DATA), ("Preprocessing / merge", C_PREP), ("Graph construction", C_GRAPH),
        ("Stage 1 / primary model path", C_STAGE1), ("Decision", C_DECIDE),
        ("Stage 2 (GWR)", C_STAGE2), ("Benchmark models", C_BENCH), ("Validation / output", C_OUT),
    ]
    handles = [mpatches.Patch(facecolor=c, edgecolor="#555555", linewidth=0.8, label=l)
               for l, c in legend_items]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
               ncol=2, fontsize=7.6, frameon=False)

    out = figs_dir / "Figure1.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


# ─────────────────────────────────────────────────────────────────────
# Figure 2 — study area: regional context + zoomed station map
# ─────────────────────────────────────────────────────────────────────
def make_study_area(outputs_dir: Path, boundary_shp: Path, countries_shp: Path,
                    station_csv: Path, figs_dir: Path, dpi: int) -> None:
    import geopandas as gpd
    import matplotlib.pyplot as plt
    import pandas as pd

    isan = gpd.read_file(boundary_shp).to_crs("EPSG:4326")
    world = gpd.read_file(countries_shp).to_crs("EPSG:4326")
    region = world[world["NAME"].isin(["Thailand", "Laos", "Cambodia", "Myanmar", "Vietnam"])]

    cv = pd.read_csv(outputs_dir / "cv_predictions.csv")
    station_ids = sorted(cv["station_id"].unique())
    reg = pd.read_csv(station_csv)
    reg["station_ID"] = reg["station_ID"].str.lower()
    stations = reg[reg["station_ID"].isin(station_ids)].copy()

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})

    # ---- (a) regional context ---------------------------------------------
    region.plot(ax=axL, color="#eeeeee", edgecolor="#999999", linewidth=0.6)
    thailand = region[region["NAME"] == "Thailand"]
    thailand.plot(ax=axL, color="#f7f2e9", edgecolor="#999999", linewidth=0.6)
    isan.dissolve().plot(ax=axL, color="#d95f02", edgecolor="#8c3d02", linewidth=0.8, alpha=0.9)

    # Country labels are placed by hand rather than at each polygon's
    # representative_point(): that point is computed on the country's full
    # geometry, and for a country like Myanmar, whose landmass centre lies
    # far outside this cropped view, it can fall right at or past the map
    # edge. Hand-placed points keep every label inside the visible frame
    # with a safe margin, regardless of how much of that country is cropped
    # out of view.
    axL_xlim = (95.5, 109.5)
    axL_ylim = (5.0, 21.5)
    country_labels = {
        "Myanmar": (97.6, 17.6),
        "Laos": (104.3, 18.6),
        "Cambodia": (104.3, 12.5),
        "Vietnam": (107.0, 13.8),
    }
    for name, (lx, ly) in country_labels.items():
        axL.text(lx, ly, name, fontsize=6.5, ha="center", color="#555555", style="italic")
    axL.text(99.6, 15.2, "Thailand", fontsize=7, ha="center", color="#555555", style="italic")
    axL.annotate("Isan\n(study area)", xy=(103.2, 16.2), xytext=(97.3, 19.6),
                  fontsize=7.5, ha="left", va="center", color="#8c3d02", fontweight="bold",
                  arrowprops=dict(arrowstyle="-", color="#8c3d02", lw=0.8))

    axL.set_xlim(*axL_xlim)
    axL.set_ylim(*axL_ylim)
    axL.set_xticks([])
    axL.set_yticks([])
    for spine in axL.spines.values():
        spine.set_visible(True)
        spine.set_color("#999999")
    axL.set_title("(a) Regional context", fontsize=9.5, loc="left")

    # ---- (b) zoomed study area with stations -------------------------------
    isan.plot(ax=axR, color="#f7f2e9", edgecolor="#8c3d02", linewidth=0.9)
    isan.boundary.plot(ax=axR, color="#bbbbbb", linewidth=0.5)  # province lines lighter than outer boundary
    axR.scatter(stations["Longitude"], stations["Latitude"], s=42, marker="^",
                 facecolor="#1b7837", edgecolor="white", linewidth=0.6, zorder=5,
                 label=f"PM$_{{2.5}}$ monitoring station (n={len(stations)})")

    axR.set_xlim(100.2, 106.1)
    axR.set_ylim(13.8, 18.7)
    axR.set_xlabel("Longitude (°E)", fontsize=8)
    axR.set_ylabel("Latitude (°N)", fontsize=8)
    axR.tick_params(labelsize=7)
    axR.spines[["top", "right"]].set_visible(False)
    axR.legend(fontsize=7.5, frameon=False, loc="lower left")
    axR.set_title("(b) Northeastern Thailand (Isan) station network", fontsize=9.5, loc="left")

    # scale bar (equirectangular approx. at the study area's mean latitude)
    lat0 = 16.2
    km_per_deg_lon = 111.320 * np.cos(np.radians(lat0))
    bar_km = 100
    bar_deg = bar_km / km_per_deg_lon
    x0, y0 = 100.55, 14.05
    axR.plot([x0, x0 + bar_deg], [y0, y0], color="black", lw=2, solid_capstyle="butt")
    axR.text(x0 + bar_deg / 2, y0 + 0.09, f"{bar_km} km", ha="center", fontsize=6.5)

    # north arrow
    axR.annotate("N", xy=(105.7, 18.3), xytext=(105.7, 17.75),
                  ha="center", fontsize=8, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))

    fig.tight_layout()
    out = figs_dir / "Figure2.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


# ─────────────────────────────────────────────────────────────────────
# Figure 3 — pooled CV performance, dumbbell (slope) plot
#
# A grouped bar chart spends four bars per model to show what is really a
# single quantity per model: the gap between random-fold and site-based
# performance. A dumbbell/slope plot (Tufte's slope graph crossed with a
# dot plot; see e.g. Data Viz Project's "Dumbbell Plot" entry) draws that
# gap directly as a line between two dots, one per scheme, so the size and
# direction of the drop is the visual object itself rather than something
# the reader has to compute by comparing bar heights.
# ─────────────────────────────────────────────────────────────────────
def make_cv_bars(outputs_dir: Path, figs_dir: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt

    cv = pd.read_csv(outputs_dir / "cv_overall.csv")
    cv["model"] = pd.Categorical(cv["model"], categories=MODEL_ORDER, ordered=True)
    cv = cv.sort_values("model")

    y = np.arange(len(MODEL_ORDER))
    color_random = "#66a5ad"
    color_site = "#d95f02"

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, metric, xlab in zip(axes, ["R2", "RMSE"], ["$R^2$", "RMSE (µg m$^{-3}$)"]):
        random_vals = cv[cv.scheme == "random_10fold"].set_index("model").loc[MODEL_ORDER, metric].values
        site_vals = cv[cv.scheme == "site_based"].set_index("model").loc[MODEL_ORDER, metric].values

        ax.hlines(y, random_vals, site_vals, color="#bbbbbb", lw=2.2, zorder=1)
        ax.scatter(random_vals, y, s=70, color=color_random, edgecolor="white",
                    linewidth=0.6, zorder=3, label="Random 10-fold")
        ax.scatter(site_vals, y, s=70, color=color_site, edgecolor="white",
                    linewidth=0.6, zorder=3, label="Site-based")

        for yi, r, s in zip(y, random_vals, site_vals):
            drop = r - s if metric == "R2" else s - r
            sign = "-" if metric == "R2" else "+"  # ASCII hyphen: Noto Serif lacks U+2212
            ax.annotate(f"{sign}{abs(drop):.2f}", xy=((r + s) / 2, yi), xytext=(0, 7),
                         textcoords="offset points", ha="center", fontsize=6.5, color="#555555")

        ax.set_xlabel(xlab)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if metric == "R2":
            ax.set_xlim(0, 1.0)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(MODEL_LABELS, fontsize=9)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Random 10-fold vs. site-based cross-validation performance", fontsize=10, y=1.00)
    fig.tight_layout()
    out = figs_dir / "Figure3.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


# ─────────────────────────────────────────────────────────────────────
# Figure 4 — observed vs. predicted scatter (site-based CV)
#
# Each panel's point-density colour is put on one shared log-count scale
# (rather than Matplotlib's default of auto-scaling every hexbin panel to
# its own local maximum) with a single shared colorbar, so density can be
# compared across models rather than only within one panel. Panels are
# close to square (rather than the wide, flattened aspect ratio a single
# short row otherwise forces), each carries R^2, RMSE, and n rather than
# R^2 alone, and a solid least-squares fit line is drawn alongside the 1:1
# reference so systematic bias is visible directly, not just inferable
# from where the point cloud sits relative to the dashed line.
# ─────────────────────────────────────────────────────────────────────
def make_scatter(outputs_dir: Path, figs_dir: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    preds = pd.read_csv(outputs_dir / "cv_predictions.csv")
    preds = preds[preds.scheme == "site_based"]

    fig, axes = plt.subplots(1, 5, figsize=(16.5, 4.6), sharex=True, sharey=True)
    lims = (0, 160)
    hbs = []
    fit_color = "#1b4f72"
    for ax, model, label in zip(axes, MODEL_ORDER, MODEL_LABELS):
        sub = preds[preds.model == model]
        y_true = sub.y_true.to_numpy()
        y_pred = sub.y_pred.to_numpy()

        hb = ax.hexbin(y_true, y_pred, gridsize=42, cmap="YlOrRd", mincnt=1,
                        extent=[*lims, *lims])
        hbs.append(hb)

        one_to_one, = ax.plot(lims, lims, color="black", lw=1.0, ls="--", zorder=4)
        slope, intercept = np.polyfit(y_true, y_pred, 1)
        fit_line, = ax.plot(lims, [slope * x + intercept for x in lims],
                              color=fit_color, lw=1.3, zorder=4)

        r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        stats = f"$R^2$ = {r2:.3f}\nRMSE = {rmse:.2f}\n$n$ = {len(sub):,}"
        ax.text(0.05, 0.95, stats, transform=ax.transAxes, fontsize=8.2, va="top", linespacing=1.6)

        ax.set_title(label, fontsize=10)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Observed (µg m$^{-3}$)", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)

    # put every panel's hexbin count on one shared log scale
    vmax = max(hb.get_array().max() for hb in hbs)
    norm = LogNorm(vmin=1, vmax=vmax)
    for hb in hbs:
        hb.set_norm(norm)

    axes[0].set_ylabel("Predicted (µg m$^{-3}$)", fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.suptitle("Site-based cross-validation: observed vs. predicted PM$_{2.5}$",
                 fontsize=11, y=0.99)
    fig.legend([one_to_one, fit_line], ["1:1 line", "Least-squares fit"],
                loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, fontsize=8.5, frameon=False)
    cbar = fig.colorbar(hbs[-1], ax=axes, fraction=0.018, pad=0.015)
    cbar.set_label("Station-days per hexagon", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)
    out = figs_dir / "Figure4.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


# ─────────────────────────────────────────────────────────────────────
# Figure 5 — seasonal R2, annotated heatmap
#
# A 5-model x 3-season grouped bar chart asks the reader to compare 15 bar
# heights across three separate clusters. An annotated heatmap (model x
# season matrix, cell colour = R2, exact value printed in the cell) is the
# now-standard replacement for exactly this kind of small performance
# matrix in ML papers: colour carries the at-a-glance pattern, the printed
# number keeps the precision a bar chart implies but a heatmap alone would
# lose.
# ─────────────────────────────────────────────────────────────────────
def make_seasonal_bars(outputs_dir: Path, figs_dir: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt

    strat = pd.read_csv(outputs_dir / "cv_stratified.csv")
    strat = strat[(strat.stratum == "season") & (strat.scheme == "site_based")]

    mat = np.array([
        [strat[(strat.model == m) & (strat.value == s)]["R2"].values[0] for s in SEASON_ORDER]
        for m in MODEL_ORDER
    ])

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=mat.max() * 1.05, aspect="auto")

    ax.set_xticks(range(len(SEASON_ORDER)))
    ax.set_xticklabels(SEASON_LABELS, fontsize=9)
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels(MODEL_LABELS, fontsize=9)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # gridlines between cells
    ax.set_xticks(np.arange(-0.5, len(SEASON_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(MODEL_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

    # value + best-in-season marker
    best_row = mat.argmax(axis=0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            txt_color = "white" if mat[i, j] > mat.max() * 0.6 else "#1a1a1a"
            weight = "bold" if i == best_row[j] else "normal"
            marker = " *" if i == best_row[j] else ""
            ax.text(j, i, f"{mat[i, j]:.3f}{marker}", ha="center", va="center",
                     fontsize=9, color=txt_color, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Site-based $R^2$", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    ax.set_title("* highest $R^2$ in that season", fontsize=7.5, loc="right", style="italic", pad=8)
    fig.tight_layout()
    out = figs_dir / "Figure5.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


# ─────────────────────────────────────────────────────────────────────
# Figure 6 — region-wide monthly mean trend
# ─────────────────────────────────────────────────────────────────────
def make_monthly_trend(outputs_dir: Path, figs_dir: Path, dpi: int) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    df = pd.read_csv(outputs_dir / "pm25_spatial_stats.csv")
    m = df[df.period_type == "monthly"].copy()
    m["date"] = pd.to_datetime(m["period"] + "-01")
    m = m.sort_values("date")

    fig, ax = plt.subplots(figsize=(7.8, 3.4))

    # shade the hot-dry season (Mar-May) each year so the burning-season
    # peaks read as a recurring period, not three unrelated bumps
    for yr in sorted(m["date"].dt.year.unique()):
        ax.axvspan(pd.Timestamp(f"{yr}-03-01"), pd.Timestamp(f"{yr}-06-01"),
                    color="#fdae61", alpha=0.15, zorder=0,
                    label="Hot-dry season" if yr == sorted(m["date"].dt.year.unique())[0] else None)

    ax.fill_between(m["date"], m["p25"], m["p75"], color="#d95f02", alpha=0.2, label="IQR (p25-p75)")
    ax.plot(m["date"], m["mean"], color="#d95f02", lw=1.8, marker="o", ms=3.5, label="Regional mean")
    ax.axhline(15, color="#1b9e77", lw=1.1, ls="--", label="WHO 24-h AQG (15 µg/m$^3$)")
    ax.axhline(37.5, color="#7570b3", lw=1.1, ls="--", label="Thai 24-h NAAQS (37.5 µg/m$^3$)")
    ax.set_ylabel("PM$_{2.5}$ (µg/m$^3$)")
    ax.set_xlabel("Month")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, None)
    ax.set_xlim(m["date"].min(), m["date"].max())
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    out = figs_dir / "Figure6.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    logger.info("Saved %s", out)


# ─────────────────────────────────────────────────────────────────────
# Province ranking — single source of truth shared by Figures 7-8 and the
# manuscript's province table (tab:province), so the index number printed
# on a province in the maps always matches the same province's row number
# in the table.
# ─────────────────────────────────────────────────────────────────────
def province_ranking(outputs_dir: Path, boundary_shp: Path, years: list[int]):
    """Zonal annual-mean PM2.5 by province, ranked by multi-year average.

    Returns a GeoDataFrame, one row per province, sorted descending by the
    multi-year mean, with a `rank` column (1 = highest multi-year mean) and
    a `label_point` column (a point guaranteed to fall inside the polygon,
    for label placement) added.
    """
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask

    predictions_dir = outputs_dir / "pm25_predictions"
    gdf = gpd.read_file(boundary_shp).to_crs("EPSG:4326")

    for year in years:
        with rasterio.open(predictions_dir / f"pm25_annual_{year}.tif") as src:
            vals = []
            for _, row in gdf.iterrows():
                out, _ = mask(src, [row.geometry], crop=True, nodata=src.nodata)
                arr = out[0]
                v = arr[arr != src.nodata]
                vals.append(float(v.mean()) if v.size else np.nan)
        gdf[f"mean_{year}"] = vals

    gdf["mean_3yr"] = gdf[[f"mean_{y}" for y in years]].mean(axis=1)
    gdf = gdf.sort_values("mean_3yr", ascending=False).reset_index(drop=True)
    gdf["rank"] = gdf.index + 1
    gdf["label_point"] = gdf.geometry.representative_point()
    return gdf


def _label_provinces(ax, ranking) -> None:
    """Draw the province rank number at its representative point, with a
    white halo so the label stays legible over both light and dark cells
    of the YlOrRd colormap."""
    import matplotlib.patheffects as pe

    for _, row in ranking.iterrows():
        pt = row["label_point"]
        ax.text(pt.x, pt.y, str(int(row["rank"])), ha="center", va="center",
                 fontsize=5.5, fontweight="bold", color="black", zorder=5,
                 path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])


def print_province_table(outputs_dir: Path, boundary_shp: Path, years: list[int]) -> None:
    """Print the province ranking as LaTeX table rows, ready to paste into
    manuscript.tex's tab:province, so the table and the map labels are
    always generated from the same numbers."""
    ranking = province_ranking(outputs_dir, boundary_shp, years)
    for _, row in ranking.iterrows():
        vals = " & ".join(f"{row[f'mean_{y}']:.1f}" for y in years)
        print(f"{int(row['rank'])} & {row['P_NAME_E'].title()} & {vals} & {row['mean_3yr']:.1f}\\\\")


# ─────────────────────────────────────────────────────────────────────
# Figure 7 — WHO / Thai exceedance maps
# ─────────────────────────────────────────────────────────────────────
def make_exceedance_maps(outputs_dir: Path, boundary_shp: Path, figs_dir: Path, dpi: int,
                         years: list[int]) -> None:
    import matplotlib.pyplot as plt
    import rasterio

    predictions_dir = outputs_dir / "pm25_predictions"
    ranking = province_ranking(outputs_dir, boundary_shp, years)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    panels = [
        ("pm25_exceedance_who_24hr.tif", "WHO 24-h guideline (15 µg m$^{-3}$)"),
        ("pm25_exceedance_thai_24hr.tif", "Thai 24-h NAAQS (37.5 µg m$^{-3}$)"),
    ]
    im = None
    for ax, (fname, title) in zip(axes, panels):
        with rasterio.open(predictions_dir / fname) as src:
            arr = src.read(1)
            arr = np.where(arr == src.nodata, np.nan, arr) * 100
            im = ax.imshow(arr, cmap="YlOrRd", vmin=0, vmax=100,
                            extent=[src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top])
        ranking.boundary.plot(ax=ax, color="black", linewidth=0.5)
        _label_provinces(ax, ranking)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    cbar = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cbar.set_label("Days exceeding guideline, 2023-2025 (%)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    # Deliberately no in-image caption text here: it would bake a raw LaTeX
    # label like "tab:province" into the PNG, which can't resolve to "Table 6"
    # the way \ref{} does in the real caption in manuscript.tex. The
    # province-numbering explanation belongs in that LaTeX caption instead.
    out = figs_dir / "Figure7.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


# ─────────────────────────────────────────────────────────────────────
# Figure 8 — annual mean maps
# ─────────────────────────────────────────────────────────────────────
def make_annual_maps(outputs_dir: Path, boundary_shp: Path, grid_dir: Path, station_csv: Path,
                     figs_dir: Path, dpi: int, years: list[int],
                     vmin: float = 10, vmax: float = 45) -> None:
    """Annual mean PM2.5 maps, draped over hillshaded terrain with a
    lat/lon graticule, scale bar, north arrow, and the station network
    itself overlaid, rather than flat, unreferenced colour fills. The
    terrain relief is real: Isan is mostly the flat Khorat Plateau, but its
    northern and southwestern rim (Loei, Chaiyaphum) climbs to over 1000 m,
    and that relief is exactly where several of the highest PM2.5 provinces
    in Table tab:province sit, so showing it is not just decorative."""
    import matplotlib.pyplot as plt
    import pandas as pd
    import rasterio
    from matplotlib.colors import LightSource
    from matplotlib.lines import Line2D

    predictions_dir = outputs_dir / "pm25_predictions"
    ranking = province_ranking(outputs_dir, boundary_shp, years)

    cv = pd.read_csv(outputs_dir / "cv_predictions.csv")
    station_ids = sorted(cv["station_id"].unique())
    reg = pd.read_csv(station_csv)
    reg["station_ID"] = reg["station_ID"].str.lower()
    stations = reg[reg["station_ID"].isin(station_ids)]

    with rasterio.open(Path(grid_dir) / "elev.tif") as src:
        elev = src.read(1)
        elev = np.where(np.isfinite(elev), elev, np.nanmin(elev[np.isfinite(elev)]))
    ls = LightSource(azdeg=315, altdeg=45)
    hillshade = ls.hillshade(elev, vert_exag=25, dx=1000, dy=1000)

    # Crop the view to Isan's own footprint plus a small buffer, rather than
    # the full rectangular raster extent: the province outline is a rounded
    # blob well inside that rectangle, so showing the whole bounding box
    # wastes a third of each panel on flat padding outside any province.
    pad = 0.18
    bx0, by0, bx1, by1 = ranking.total_bounds
    view = (bx0 - pad, bx1 + pad, by0 - pad, by1 + pad)

    n = len(years)
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 5.0), sharey=True)
    if n == 1:
        axes = [axes]
    im = None
    for i, (ax, year) in enumerate(zip(axes, years)):
        with rasterio.open(predictions_dir / f"pm25_annual_{year}.tif") as src:
            arr = src.read(1)
            arr = np.where(arr == src.nodata, np.nan, arr)
            extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]

        ax.imshow(hillshade, cmap="gray", vmin=0.2, vmax=1.0, extent=extent, zorder=0)
        im = ax.imshow(np.ma.masked_invalid(arr), cmap="YlOrRd", vmin=vmin, vmax=vmax,
                        extent=extent, alpha=0.82, zorder=1)
        ranking.boundary.plot(ax=ax, color="#4d3319", linewidth=0.7, zorder=2)
        ax.scatter(stations["Longitude"], stations["Latitude"], s=14, marker="^",
                    facecolor="#2166ac", edgecolor="white", linewidth=0.4, zorder=4)
        _label_provinces(ax, ranking)

        ax.set_title(str(year), fontsize=13, fontweight="bold", pad=6)
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
        ax.set_xlabel("Longitude (\N{DEGREE SIGN}E)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        for spine in ax.spines.values():
            spine.set_color("#999999")
            spine.set_linewidth(0.6)

        if i == 0:
            ax.set_ylabel("Latitude (\N{DEGREE SIGN}N)", fontsize=8)

        if i == n - 1:
            lat0 = 16.2
            km_per_deg_lon = 111.320 * np.cos(np.radians(lat0))
            bar_km = 100
            bar_deg = bar_km / km_per_deg_lon
            x0, y0 = view[0] + 0.15, view[2] + 0.15
            ax.plot([x0, x0 + bar_deg], [y0, y0], color="black", lw=2.2, solid_capstyle="butt", zorder=5)
            ax.text(x0 + bar_deg / 2, y0 + 0.10, f"{bar_km} km", ha="center", fontsize=7, zorder=5)
            ax.annotate("N", xy=(view[1] - 0.35, view[3] - 0.45),
                         xytext=(view[1] - 0.35, view[3] - 0.95),
                         ha="center", fontsize=9, fontweight="bold", zorder=5,
                         arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3))

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    legend_handles = [
        Line2D([], [], marker="^", linestyle="", markerfacecolor="#2166ac",
               markeredgecolor="white", markersize=6, label=f"PM$_{{2.5}}$ station (n={len(stations)})"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.965),
                ncol=1, fontsize=8.5, frameon=False)

    cbar = fig.colorbar(im, ax=axes, fraction=0.022, pad=0.015)
    cbar.set_label("Annual mean PM$_{2.5}$ (µg m$^{-3}$)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    # See make_exceedance_maps: the province-numbering note goes in the
    # LaTeX caption, not baked into the image.
    out = figs_dir / "Figure8.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


# ─────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────
FIGURE_FUNCS = {
    "flowchart": "make_flowchart",
    "studyarea": "make_study_area",
    "cv": "make_cv_bars",
    "scatter": "make_scatter",
    "seasonal": "make_seasonal_bars",
    "trend": "make_monthly_trend",
    "exceedance": "make_exceedance_maps",
    "maps": "make_annual_maps",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Regenerate the manuscript's Results figures from pipeline outputs.")
    p.add_argument("--outputs-dir", default="outputs", help="Pipeline output directory (default: outputs)")
    p.add_argument("--boundary-shp", default="data/shp/01boundary_northeast.shp",
                    help="Isan province boundary shapefile")
    p.add_argument("--countries-shp",
                    default="data/shp/ne_50m_admin_0_countries/ne_50m_admin_0_countries.shp",
                    help="Natural Earth admin-0 countries shapefile (for Figure 2's regional inset)")
    p.add_argument("--station-csv", default="data/Air4Thai_station.csv",
                    help="Station registry (id, name, lat/lon) for Figures 2 and 8")
    p.add_argument("--grid-dir", default="data/grids",
                    help="Predictor raster grid directory; elev.tif here is used for Figure 8's hillshade")
    p.add_argument("--figs-dir", default="manuscript/figs", help="Where to write the PNGs")
    p.add_argument("--dpi", type=int, default=500, help="Output resolution (journal minimum: 400)")
    p.add_argument("--years", default="2023,2024,2025", help="Years to include in the annual maps figure")
    p.add_argument("--figures", default="all",
                    help="Comma-separated subset to (re)generate: "
                         f"{','.join(FIGURE_FUNCS)}, or 'all' (default)")
    p.add_argument("--print-province-table", action="store_true",
                    help="Print tab:province's rows (with the same rank numbers used to "
                         "label Figures 7-8) as LaTeX and exit, instead of drawing figures.")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    args = parse_args()

    outputs_dir = Path(args.outputs_dir)
    boundary_shp = Path(args.boundary_shp)
    countries_shp = Path(args.countries_shp)
    station_csv = Path(args.station_csv)
    grid_dir = Path(args.grid_dir)
    figs_dir = Path(args.figs_dir)
    years = [int(y) for y in args.years.split(",")]

    if args.print_province_table:
        print_province_table(outputs_dir, boundary_shp, years)
        return

    _apply_mdpi_style()
    figs_dir.mkdir(parents=True, exist_ok=True)

    requested = list(FIGURE_FUNCS) if args.figures == "all" else [f.strip() for f in args.figures.split(",")]
    unknown = set(requested) - set(FIGURE_FUNCS)
    if unknown:
        raise SystemExit(f"Unknown figure name(s): {sorted(unknown)}. Choose from {list(FIGURE_FUNCS)} or 'all'.")

    if "flowchart" in requested:
        make_flowchart(figs_dir, args.dpi)
    if "studyarea" in requested:
        make_study_area(outputs_dir, boundary_shp, countries_shp, station_csv, figs_dir, args.dpi)
    if "cv" in requested:
        make_cv_bars(outputs_dir, figs_dir, args.dpi)
    if "scatter" in requested:
        make_scatter(outputs_dir, figs_dir, args.dpi)
    if "seasonal" in requested:
        make_seasonal_bars(outputs_dir, figs_dir, args.dpi)
    if "trend" in requested:
        make_monthly_trend(outputs_dir, figs_dir, args.dpi)
    if "exceedance" in requested:
        make_exceedance_maps(outputs_dir, boundary_shp, figs_dir, args.dpi, years)
    if "maps" in requested:
        make_annual_maps(outputs_dir, boundary_shp, grid_dir, station_csv, figs_dir, args.dpi, years)

    logger.info("Done. Figures written to %s", figs_dir)


if __name__ == "__main__":
    main()
