"""Build the directed atmospheric station graph for the ST-GAT.

Each day's graph has:
  - Nodes  : monitoring stations in northeastern Thailand
  - Edges  : directed, station i → station j
  - Weight : combined distance-decay × wind-alignment score

Distance weight  : w_dist(i,j) = exp(-d_ij² / (2σ²))
Wind alignment   : w_wind(i→j,t) = max(0, cos(wind_dir_i(t) − bearing(i→j)))
Combined weight  : w(i→j,t) = (1−α)·w_dist + α·w_wind   (α from config)

Self-loops are added so every station keeps its own representation
after graph convolution.
"""
from __future__ import annotations

import numpy as np


def haversine_km(lat1: float, lon1: float,
                 lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi  = np.radians(lat2 - lat1)
    dlam  = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def bearing_deg(lat1: float, lon1: float,
                lat2: float, lon2: float) -> float:
    """Bearing from (lat1,lon1) → (lat2,lon2), degrees clockwise from north."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlam = np.radians(lon2 - lon1)
    x = np.sin(dlam) * np.cos(phi2)
    y = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlam)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def build_static_matrices(lats: np.ndarray,
                           lons: np.ndarray,
                           sigma_km: float = 150.0) -> tuple[np.ndarray, np.ndarray]:
    """Pre-compute distance-weight and bearing matrices (station-constant).

    Returns
    -------
    dist_w   : (N, N) Gaussian distance-weight matrix
    bearings : (N, N) bearing_ij matrix (degrees, i → j)
    """
    N = len(lats)
    dist_km  = np.zeros((N, N))
    bearings = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            dist_km[i, j]  = haversine_km(lats[i], lons[i], lats[j], lons[j])
            bearings[i, j] = bearing_deg(lats[i], lons[i], lats[j], lons[j])
    dist_w = np.exp(-(dist_km ** 2) / (2 * sigma_km ** 2))
    np.fill_diagonal(dist_w, 0.0)   # self-loops added later
    return dist_w, bearings


def build_daily_adjacency(dist_w: np.ndarray,
                           bearings: np.ndarray,
                           wind_dir_to: np.ndarray,
                           alpha: float = 0.6,
                           threshold: float = 0.05,
                           self_loops: bool = True) -> np.ndarray:
    """Build one day's weighted adjacency matrix.

    Parameters
    ----------
    dist_w       : (N, N) Gaussian distance weights (precomputed, static)
    bearings     : (N, N) bearing from i to j (degrees, static)
    wind_dir_to  : (N,) wind direction each station blows TOWARD (degrees)
    alpha        : weight of wind term vs. distance term
    threshold    : set edges below this combined weight to zero
    self_loops   : add w=1 self-loops on diagonal

    Returns
    -------
    adj : (N, N) float32 weighted adjacency matrix
    """
    N = dist_w.shape[0]
    has_wind = not np.all(np.isnan(wind_dir_to))

    if has_wind:
        # Wind alignment: cos(wind_dir_from_i − bearing_i→j)
        # High value → station i's wind blows toward j (i is upwind of j)
        wd = np.where(np.isnan(wind_dir_to), 0.0, wind_dir_to)
        angle_diff = np.radians(wd[:, np.newaxis] - bearings)  # (N, N)
        wind_w = np.clip(np.cos(angle_diff), 0, None)
        adj = (1 - alpha) * dist_w + alpha * wind_w * dist_w
    else:
        adj = dist_w.copy()

    # Zero out weak edges
    adj[adj < threshold] = 0.0

    if self_loops:
        np.fill_diagonal(adj, 1.0)

    return adj.astype(np.float32)


class GraphBuilder:
    """Manages static precomputation and per-day adjacency construction."""

    def __init__(self, lats: np.ndarray, lons: np.ndarray,
                 sigma_km: float = 150.0,
                 alpha: float = 0.6,
                 threshold: float = 0.05,
                 self_loops: bool = True,
                 directed: bool = True):
        self.lats      = lats
        self.lons      = lons
        self.sigma_km  = sigma_km
        self.alpha     = alpha
        self.threshold = threshold
        self.self_loops = self_loops
        self.directed   = directed
        self.dist_w, self.bearings = build_static_matrices(lats, lons, sigma_km)

    def adjacency(self, wind_dir_to: np.ndarray) -> np.ndarray:
        """Return (N, N) weighted adjacency for one day given station wind directions."""
        adj = build_daily_adjacency(
            self.dist_w, self.bearings, wind_dir_to,
            alpha=self.alpha, threshold=self.threshold,
            self_loops=self.self_loops,
        )
        if not self.directed:
            # Symmetrise: take max of (i→j) and (j→i)
            adj = np.maximum(adj, adj.T)
        return adj
