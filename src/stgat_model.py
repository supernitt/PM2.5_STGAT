"""Spatial-Temporal Graph Attention Network (ST-GAT) for PM2.5 estimation.

Architecture (Stage 1):
  1. Input projection  : Linear(F, H)
  2. Temporal GRU      : GRU(H, H) over K past days → h_t ∈ ℝ^(N × H)
  3. Spatial GAT       : n_gat_layers × GATLayer(H, H, heads) → h_s ∈ ℝ^(N × H)
  4. Residual fusion   : h_fused = LayerNorm(h_t + h_s)
  5. Output MLP        : Linear → ReLU → Dropout → Linear → PM2.5 ∈ ℝ^(N,)

The GAT uses dense adjacency matrices (suitable for N ≤ ~100 stations).
Edge weights incorporate both geographic distance and daily wind alignment,
computed by graph_builder.GraphBuilder.
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from sklearn.utils.parallel import Parallel, delayed
except ImportError:          # sklearn < 1.1
    from joblib import Parallel, delayed

logger = logging.getLogger("pm25_stgat")


# ======================================================================
# PyTorch model definition
#
# _GATLayer and _STGAT live at module level (not nested inside a factory
# function) so that a trained model instance can be pickled: pickle needs
# to reference a class by its module + qualified name, and a class defined
# inside a function (e.g. `_build_torch_model.<locals>._STGAT`) has no such
# reachable name, which raises "Can't pickle local object" the moment
# main.py tries to checkpoint a fitted STGATModel.
# ======================================================================
class _GATLayer(nn.Module):
    """Single multi-head graph attention layer (dense adjacency)."""

    def __init__(self, in_dim: int, out_dim: int,
                 n_heads: int, dropout: float):
        super().__init__()
        assert out_dim % n_heads == 0, "out_dim must be divisible by n_heads"
        self.n_heads  = n_heads
        self.head_dim = out_dim // n_heads
        self.W        = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(n_heads, self.head_dim))
        self.attn_dst = nn.Parameter(torch.empty(n_heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.attn_dst.unsqueeze(0))
        self.dropout   = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(self, h: torch.Tensor,
                adj: torch.Tensor) -> torch.Tensor:
        """
        h   : (B, N, in_dim)  — B dates in this mini-batch, N stations
        adj : (B, N, N) weighted adjacency (0 = no edge)
        Returns (B, N, out_dim)

        Batched equivalent of the original per-date computation: every
        operation below is applied independently per batch element b,
        with B only ever appearing as a leading, never-mixed axis.
        """
        B, N, _ = h.shape
        Wh = self.W(h).view(B, N, self.n_heads, self.head_dim)  # (B, N, H, D)

        # Attention scores: e[b,i,j,h] = a_src·Wh[b,i] + a_dst·Wh[b,j]
        a_s = (Wh * self.attn_src).sum(-1)              # (B, N, H)
        a_d = (Wh * self.attn_dst).sum(-1)              # (B, N, H)
        e   = a_s.unsqueeze(2) + a_d.unsqueeze(1)       # (B, N, N, H)
        e   = F.leaky_relu(e, 0.2)

        # Incorporate edge weights before softmax (zero non-edges)
        e   = e * adj.unsqueeze(-1)                     # (B, N, N, H)
        # Mask truly absent edges for numerically stable softmax
        mask = (adj == 0).unsqueeze(-1)
        e_softmax = e.masked_fill(mask, -1e9)
        alpha = F.softmax(e_softmax, dim=2)             # normalise over neighbours j
        alpha = self.dropout(alpha)

        # Aggregate neighbours
        out = torch.einsum("bijh,bjhd->bihd", alpha, Wh)  # (B, N, H, D)
        out = F.elu(out.reshape(B, N, -1))                 # (B, N, H*D)
        return self.layer_norm(out)


class _STGAT(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int,
                 n_heads: int, n_gat_layers: int, dropout: float):
        super().__init__()
        self.hidden_dim   = hidden_dim
        self.n_gat_layers = n_gat_layers

        # Input projection
        self.input_proj = nn.Linear(n_features, hidden_dim)

        # Temporal encoder (GRU per station, shared weights)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

        # Spatial encoder (stacked GAT layers)
        self.gat_layers = nn.ModuleList([
            _GATLayer(hidden_dim, hidden_dim, n_heads, dropout)
            for _ in range(n_gat_layers)
        ])

        # Residual fusion norm
        self.fuse_norm = nn.LayerNorm(hidden_dim)

        # Output MLP: hidden → pm25
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_seq: torch.Tensor,
                adj: torch.Tensor) -> torch.Tensor:
        """
        x_seq : (B, N, K, Fdim) — B dates in this mini-batch, N stations,
                K past days, Fdim features
        adj   : (B, N, N)       — each date's own weighted adjacency
        Returns pm25 : (B, N)

        Processes an entire mini-batch of dates in one forward pass
        instead of one Python-level call per date. NOTE: the shape is
        unpacked as B, N, K, _ (not ...F) because a local variable named
        F would shadow the torch.nn.functional import used below.
        """
        B, N, K, _ = x_seq.shape

        # --- Temporal encoding ---
        x_emb = F.relu(self.input_proj(x_seq))              # (B, N, K, H)
        # GRU treats each (date, station) pair as an independent
        # sequence, exactly as before when N alone was the batch dim —
        # merging B and N here is numerically identical to running the
        # GRU once per date, just done in a single call.
        x_emb = x_emb.reshape(B * N, K, self.hidden_dim)
        _, h_t = self.gru(x_emb)                            # h_t: (1, B*N, H)
        h_t = h_t.squeeze(0).reshape(B, N, self.hidden_dim)  # (B, N, H)

        # --- Spatial encoding (GAT) ---
        h_s = h_t
        for gat in self.gat_layers:
            h_s = gat(h_s, adj)

        # --- Residual + norm ---
        h_fused = self.fuse_norm(h_t + h_s)       # (B, N, H)

        # --- PM2.5 output (clipped to non-negative) ---
        pm25 = self.output_head(h_fused).squeeze(-1)  # (B, N)
        return F.softplus(pm25)                        # smooth non-negative


def _build_torch_model(n_features: int, hidden_dim: int, n_heads: int,
                       n_gat_layers: int, dropout: float) -> _STGAT:
    """Construct the ST-GAT nn.Module."""
    return _STGAT(n_features, hidden_dim, n_heads, n_gat_layers, dropout)


# ======================================================================
# Dataset helper
# ======================================================================
@dataclass
class STGATDataset:
    """Organises panel data into tensors for ST-GAT training / inference."""
    dates:        np.ndarray      # (T,)   sorted unique dates
    station_ids:  np.ndarray      # (N,)   sorted unique station IDs
    X:            np.ndarray      # (T, N, F) predictor features (NaN-filled=0)
    Y:            np.ndarray      # (T, N)   PM2.5 targets (NaN at missing)
    wind_dir_to:  np.ndarray      # (T, N)   wind direction TO (degrees)
    lats:         np.ndarray      # (N,)
    lons:         np.ndarray      # (N,)
    predictors:   list[str]

    @staticmethod
    def from_panel(df: pd.DataFrame,
                   predictors: list[str],
                   target: str,
                   station_col: str,
                   date_col: str,
                   lat_col: str,
                   lon_col: str,
                   wind_dir_col: str = "wind_dir_to") -> "STGATDataset":
        dates       = np.array(sorted(df[date_col].unique()))
        station_ids = np.array(sorted(df[station_col].unique()))
        T, N, F     = len(dates), len(station_ids), len(predictors)
        date_idx    = {d: i for i, d in enumerate(dates)}
        sta_idx     = {s: i for i, s in enumerate(station_ids)}

        X          = np.zeros((T, N, F), dtype=np.float32)
        Y          = np.full((T, N), np.nan, dtype=np.float32)
        wind_dir   = np.full((T, N), np.nan, dtype=np.float32)
        lats       = np.zeros(N, dtype=np.float32)
        lons       = np.zeros(N, dtype=np.float32)

        for _, row in df.iterrows():
            t = date_idx[row[date_col]]
            i = sta_idx[row[station_col]]
            feats = row[predictors].to_numpy(dtype=np.float32)
            X[t, i, :] = np.where(np.isnan(feats), 0.0, feats)
            Y[t, i]    = row[target] if not pd.isna(row[target]) else np.nan
            if wind_dir_col in df.columns and not pd.isna(row.get(wind_dir_col, np.nan)):
                wind_dir[t, i] = float(row[wind_dir_col])
            lats[i] = float(row[lat_col])
            lons[i] = float(row[lon_col])

        return STGATDataset(
            dates=dates, station_ids=station_ids,
            X=X, Y=Y, wind_dir_to=wind_dir,
            lats=lats, lons=lons, predictors=predictors,
        )


# ======================================================================
# Scikit-learn–style wrapper
# ======================================================================
class STGATModel:
    """ST-GAT wrapper with fit / predict compatible with the luktarn CV harness."""

    def __init__(self,
                 predictors: list[str],
                 target: str,
                 station_col: str,
                 date_col: str,
                 lat_col: str,
                 lon_col: str,
                 graph_cfg: dict,
                 model_cfg: dict):
        self.predictors  = list(predictors)
        self.target      = target
        self.station_col = station_col
        self.date_col    = date_col
        self.lat_col     = lat_col
        self.lon_col     = lon_col
        self.graph_cfg   = graph_cfg
        self.model_cfg   = model_cfg
        self._torch_model = None
        self._graph_builder = None
        self._dataset: STGATDataset | None = None
        self._train_df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "STGATModel":
        from torch.optim import AdamW
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        from .graph_builder import GraphBuilder

        cfg   = self.model_cfg
        device = self._resolve_device(cfg.get("device", "auto"))
        logger.info("ST-GAT training on device: %s", device)

        # Kept so predict() can extend the graph to stations that were not
        # part of training (see predict() docstring) — GAT's attention
        # weights are shared across nodes, so the trained model can score a
        # station it never trained on, as long as predict() actually builds
        # a graph that includes it.
        self._train_df = df.copy()

        # --- Build dataset ---
        ds = STGATDataset.from_panel(
            df, self.predictors, self.target,
            self.station_col, self.date_col, self.lat_col, self.lon_col,
        )
        self._dataset = ds
        N, F = ds.X.shape[1], ds.X.shape[2]
        K    = cfg.get("seq_len", 7)

        # --- Graph builder (uses station coordinates) ---
        gb = GraphBuilder(
            lats=ds.lats, lons=ds.lons,
            sigma_km=self.graph_cfg.get("distance_sigma_km", 150.0),
            alpha=self.graph_cfg.get("wind_alpha", 0.6),
            threshold=self.graph_cfg.get("distance_threshold", 0.05),
            self_loops=self.graph_cfg.get("self_loops", True),
            directed=self.graph_cfg.get("directed", True),
        )
        self._graph_builder = gb

        # --- PyTorch model ---
        torch_model = _build_torch_model(
            n_features=F,
            hidden_dim=cfg.get("hidden_dim", 128),
            n_heads=cfg.get("n_heads", 4),
            n_gat_layers=cfg.get("n_gat_layers", 2),
            dropout=cfg.get("dropout", 0.2),
        ).to(device)
        self._torch_model = torch_model

        optimizer = AdamW(torch_model.parameters(),
                          lr=cfg.get("lr", 1e-3),
                          weight_decay=cfg.get("weight_decay", 1e-4))
        scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        # Valid time indices for training (need K past days)
        T = ds.X.shape[0]
        valid_t = [t for t in range(K, T) if not np.all(np.isnan(ds.Y[t]))]

        epochs   = cfg.get("epochs", 150)
        bs       = cfg.get("batch_size", 32)
        patience = cfg.get("patience", 20)
        clip     = cfg.get("clip_grad", 1.0)

        best_loss, no_improve = float("inf"), 0
        best_state = None
        rng = np.random.default_rng(42)

        for epoch in range(1, epochs + 1):
            torch_model.train()
            rng.shuffle(valid_t)
            epoch_loss, n_batches = 0.0, 0

            for batch_start in range(0, len(valid_t), bs):
                batch_t = valid_t[batch_start:batch_start + bs]

                # Gather this mini-batch's per-date arrays (cheap CPU/numpy
                # work) up front, then do ONE combined transfer + forward +
                # backward pass instead of one Python-level model call per
                # date. This is what actually keeps the GPU fed — the old
                # per-date loop launched dozens of tiny kernels per batch.
                x_seq_np = np.stack([ds.X[t - K:t] for t in batch_t], axis=0)  # (B, K, N, F)
                x_seq_np = x_seq_np.transpose(0, 2, 1, 3)                       # (B, N, K, F)
                adj_np = np.stack(
                    [gb.adjacency(ds.wind_dir_to[t]) for t in batch_t], axis=0
                )                                                               # (B, N, N)
                y_np = ds.Y[batch_t]                                            # (B, N)
                mask_np = ~np.isnan(y_np)
                date_has_valid = mask_np.any(axis=1)
                if not date_has_valid.any():
                    continue

                x_seq = torch.tensor(x_seq_np, dtype=torch.float32, device=device)
                adj   = torch.tensor(adj_np,   dtype=torch.float32, device=device)
                mask  = torch.tensor(mask_np,  dtype=torch.bool,    device=device)
                y_safe = torch.tensor(np.where(mask_np, y_np, 0.0),
                                      dtype=torch.float32, device=device)

                y_pred = torch_model(x_seq, adj)                                # (B, N)
                # Per-date mean squared error (matches the original: each
                # date contributes one loss value, regardless of how many
                # stations reported that day), then averaged across the
                # dates in this batch that have >=1 valid station.
                diff = torch.where(mask, y_pred - y_safe, torch.zeros_like(y_pred))
                sq_err = diff ** 2
                valid_counts = mask.sum(dim=1).clamp(min=1)                     # (B,)
                per_date_mse = sq_err.sum(dim=1) / valid_counts                 # (B,)
                date_has_valid_t = torch.tensor(date_has_valid, device=device)
                batch_loss = per_date_mse[date_has_valid_t].mean()

                optimizer.zero_grad()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(torch_model.parameters(), clip)
                optimizer.step()
                epoch_loss += batch_loss.item()
                n_batches  += 1

            if n_batches == 0:
                continue
            mean_loss = epoch_loss / n_batches
            scheduler.step(mean_loss)

            if mean_loss < best_loss - 1e-6:
                best_loss   = mean_loss
                best_state  = {k: v.cpu().clone() for k, v in torch_model.state_dict().items()}
                no_improve  = 0
            else:
                no_improve += 1

            if epoch % 10 == 0:
                logger.info("ST-GAT epoch %3d/%d | loss=%.4f | best=%.4f | "
                            "no_improve=%d",
                            epoch, epochs, mean_loss, best_loss, no_improve)

            if no_improve >= patience:
                logger.info("Early stopping at epoch %d (best loss=%.4f)",
                            epoch, best_loss)
                break

        if best_state is not None:
            torch_model.load_state_dict(best_state)
        torch_model.eval()
        logger.info("ST-GAT training done. Best MSE loss: %.4f", best_loss)
        return self

    # ------------------------------------------------------------------
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return PM2.5 predictions aligned with rows in df.

        Builds the graph over the union of training stations and any
        stations present only in `df` (e.g. held-out stations under
        site-based cross-validation), so a trained model can score a
        station it never saw during training. This is a proper inductive
        use of the architecture, not an approximation: the GAT layers'
        attention weights and the GRU's weights are shared across nodes,
        not node-specific, so nothing about the trained weights assumes a
        fixed station set. An earlier version of this method reused only
        the training station index, which silently returned NaN for
        every row under site-based cross-validation, since a held-out
        station can, by construction, never appear in that index.
        """
        from .graph_builder import GraphBuilder

        device = self._resolve_device(self.model_cfg.get("device", "auto"))
        torch_model = self._torch_model.to(device)
        torch_model.eval()
        K = self.model_cfg.get("seq_len", 7)

        # Combine the stored training rows with the incoming df so the
        # K-day context window and the graph cover every station that
        # needs to be scored. Where the same (station, date) appears in
        # both (only possible under random-fold CV, and even then the
        # splits are disjoint by construction), keep the training row.
        combined_df = pd.concat([self._train_df, df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(
            subset=[self.station_col, self.date_col], keep="first")

        ds = STGATDataset.from_panel(
            combined_df, self.predictors, self.target,
            self.station_col, self.date_col, self.lat_col, self.lon_col,
        )
        gb = GraphBuilder(
            lats=ds.lats, lons=ds.lons,
            sigma_km=self.graph_cfg.get("distance_sigma_km", 150.0),
            alpha=self.graph_cfg.get("wind_alpha", 0.6),
            threshold=self.graph_cfg.get("distance_threshold", 0.05),
            self_loops=self.graph_cfg.get("self_loops", True),
            directed=self.graph_cfg.get("directed", True),
        )

        all_dates = np.array(sorted(df[self.date_col].unique()))
        date_idx  = {d: i for i, d in enumerate(ds.dates)}
        sta_idx   = {s: i for i, s in enumerate(ds.station_ids)}

        predictions = np.full(len(df), np.nan, dtype=np.float32)

        # Only dates with a usable context window can be predicted at all;
        # gather all of them and run one batched forward pass instead of
        # one Python-level model call per date.
        valid_dates = [d for d in all_dates
                      if d in date_idx and date_idx[d] >= K]
        if not valid_dates:
            return predictions

        ts = [date_idx[d] for d in valid_dates]
        x_seq_np = np.stack([ds.X[t - K:t] for t in ts], axis=0)   # (B, K, N, F)
        x_seq_np = x_seq_np.transpose(0, 2, 1, 3)                   # (B, N, K, F)
        adj_np = np.stack(
            [gb.adjacency(ds.wind_dir_to[t]) for t in ts], axis=0
        )                                                            # (B, N, N)

        with torch.no_grad():
            x_seq = torch.tensor(x_seq_np, dtype=torch.float32, device=device)
            adj   = torch.tensor(adj_np,   dtype=torch.float32, device=device)
            y_hat = torch_model(x_seq, adj).cpu().numpy()  # (B, N)

        # Map predictions back to df rows by station_id
        for b, date in enumerate(valid_dates):
            test_rows = df[df[self.date_col] == date]
            if len(test_rows) == 0:
                continue
            for row_idx, row in test_rows.iterrows():
                sid = row[self.station_col]
                if sid in sta_idx:
                    predictions[df.index.get_loc(row_idx)] = float(
                        y_hat[b, sta_idx[sid]])

        return predictions

    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_device(device_str: str):
        if device_str == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_str)


# ======================================================================
# Hyperparameter tuning
# ======================================================================
def _eval_stgat_combo(hidden_dim: int, n_heads: int, dropout: float, lr: float,
                      train_df: pd.DataFrame, val_df: pd.DataFrame,
                      predictors: list[str], target: str,
                      station_col: str, date_col: str, lat_col: str, lon_col: str,
                      graph_cfg: dict, base_model_cfg: dict,
                      tune_epochs: int, tune_patience: int) -> tuple[dict, float]:
    """Fit+score one ST-GAT hyperparameter combo on a station-holdout split.

    Runs as a standalone unit of work so tune_stgat can parallelise across
    combos, mirroring tune_tabnet.
    """
    model_cfg = {
        **base_model_cfg,
        "hidden_dim": hidden_dim, "n_heads": n_heads, "dropout": dropout,
        "lr": lr, "epochs": tune_epochs, "patience": tune_patience,
    }
    model = STGATModel(
        predictors=predictors, target=target,
        station_col=station_col, date_col=date_col,
        lat_col=lat_col, lon_col=lon_col,
        graph_cfg=graph_cfg, model_cfg=model_cfg,
    )
    model.fit(train_df)
    y_pred = model.predict(val_df)
    y_true = val_df[target].to_numpy()
    mask = ~np.isnan(y_pred) & ~np.isnan(y_true)
    rmse = float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2))) if mask.any() else float("inf")

    params = {"hidden_dim": hidden_dim, "n_heads": n_heads,
              "dropout": dropout, "lr": lr}
    logger.info("ST-GAT tune hidden_dim=%d n_heads=%d dropout=%.2f lr=%.1e → "
                "rmse=%.4f (%d/%d val rows scored)",
                hidden_dim, n_heads, dropout, lr, rmse, int(mask.sum()), len(val_df))
    return params, rmse


def tune_stgat(df: pd.DataFrame, predictors: list[str], target: str,
              station_col: str, date_col: str, lat_col: str, lon_col: str,
              graph_cfg: dict, base_model_cfg: dict, grid: dict,
              seed: int = 42, n_jobs: int = 1,
              val_station_frac: float = 0.2) -> dict:
    """Grid search for ST-GAT hyperparameters via a station-holdout split.

    Run once on the full preprocessed panel rather than nested inside the
    outer evaluation folds, for the same reason XGBoost and TabNet are
    tuned this way (see the manuscript's Benchmark Models section): the
    outer cross-validation already refits 20 folds per hybrid model, and
    re-tuning inside every one of those folds would multiply an already
    substantial cost.

    The holdout is by *station*, not by row: a random row-based split
    would leave nearly every station represented in training regardless
    of which hyperparameters are being scored (with ~20 stations and a
    small held-out row fraction, almost no station is fully absent from
    training), so it would not exercise the same site-based
    generalisation the model is ultimately evaluated on. Requires
    STGATModel.predict() to score stations outside its own training set,
    which is what it does since it builds its graph over the union of
    training and incoming stations rather than only the training ones.
    """
    n_jobs = n_jobs if n_jobs else 1
    stations = np.array(sorted(df[station_col].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(stations)
    n_val = max(1, int(round(len(stations) * val_station_frac)))
    val_stations = set(stations[:n_val])

    val_mask = df[station_col].isin(val_stations)
    train_df = df[~val_mask].reset_index(drop=True)
    val_df   = df[val_mask].reset_index(drop=True)

    hidden_dim_list = grid.get("hidden_dim", [128])
    n_heads_list    = grid.get("n_heads", [4])
    dropout_list    = grid.get("dropout", [0.2])
    lr_list         = grid.get("lr", [1.0e-3])
    tune_epochs     = grid.get("tune_epochs", 40)
    tune_patience   = grid.get("tune_patience", 8)

    combos = list(itertools.product(hidden_dim_list, n_heads_list, dropout_list, lr_list))
    logger.info("ST-GAT tuning: %d combos, %d/%d stations held out for validation "
                "(%d tune epochs, patience %d)",
                len(combos), n_val, len(stations), tune_epochs, tune_patience)

    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_eval_stgat_combo)(
            hidden_dim, n_heads, dropout, lr,
            train_df, val_df, predictors, target,
            station_col, date_col, lat_col, lon_col,
            graph_cfg, base_model_cfg, tune_epochs, tune_patience,
        )
        for hidden_dim, n_heads, dropout, lr in combos
    )

    best_params, best_rmse = min(results, key=lambda r: r[1])
    logger.info("ST-GAT best params: %s (rmse=%.4f)", best_params, best_rmse)
    return best_params
