"""Per-pixel maximum-likelihood phase estimation for multi-offset interferometry.

Model per pixel, setting j (offset theta_j) and output port +/-:
   mu_{±,j} = A (1 ± V cos(N_ph dphi + theta_j)) + e_{±,j}
N_ph = 1 (classical DIC) or 2 (N=2 NOON). Poisson log-likelihood
   L = sum N log mu - mu.
A is profiled with its moment estimator (sum of counts minus known extras);
dphi is found by a grid search over a common prior interval |dphi| < pi/2
(identical for classical and N=2 channels, = the N=2 unambiguous interval)
followed by parabolic refinement. Pixels without any counts get a uniform
draw from the prior interval (no information), identically for all channels.
"""
from __future__ import annotations

import numpy as np


def ml_phase(Np, Nm, thetas, V, extra_p, extra_m, n_photon=1, n_grid=241, search_half=np.pi / 2,
             rng=None):
    """Np, Nm: arrays (n_settings, n_pix). extra_*: scalar or (n_settings, n_pix).
    Returns dphi_hat (n_pix,), A_hat (n_pix,)."""
    Np = np.asarray(Np, float)
    Nm = np.asarray(Nm, float)
    thetas = np.asarray(thetas, float)[:, None]
    ns = Np.shape[0]
    ep = np.broadcast_to(extra_p, Np.shape)
    em = np.broadcast_to(extra_m, Nm.shape)
    A = np.clip((Np.sum(0) + Nm.sum(0) - ep.sum(0) - em.sum(0)) / (2 * ns), 1e-6, None)
    # common prior interval for all channels (fairness): |dphi| < search_half,
    # never wider than the unambiguous interval pi / n_photon
    half = min(search_half, np.pi / n_photon)
    grid = np.linspace(-half, half, n_grid, endpoint=False)
    best_L = np.full(A.shape, -np.inf)
    L_all = np.empty((n_grid, A.size))
    for g, ph in enumerate(grid):
        c = np.cos(n_photon * ph + thetas)
        mup = np.clip(A * (1 + V * c) + ep, 1e-12, None)
        mum = np.clip(A * (1 - V * c) + em, 1e-12, None)
        # vanishingly weak tie-breaker towards 0 (flat likelihood when no counts)
        L_all[g] = (Np * np.log(mup) - mup + Nm * np.log(mum) - mum).sum(0) - 1e-9 * ph**2
    ig = np.argmax(L_all, axis=0)
    cols = np.arange(A.size)
    l0 = L_all[(ig - 1) % n_grid, cols]
    l1 = L_all[ig, cols]
    l2 = L_all[(ig + 1) % n_grid, cols]
    den = l0 - 2 * l1 + l2
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(np.abs(den) > 1e-12, 0.5 * (l0 - l2) / den, 0.0)
    step = grid[1] - grid[0]
    est = grid[ig] + np.clip(shift, -0.5, 0.5) * step
    est = np.clip(est, -half, half)
    # pixels with no recorded counts carry no information: report an
    # uninformative draw from the prior interval instead of a fixed value
    # (otherwise 'no data' would masquerade as 'phase = 0' and lower the RMSE)
    empty = (Np.sum(0) + Nm.sum(0)) == 0
    if empty.any():
        r = rng if rng is not None else np.random.default_rng(0)
        est[empty] = r.uniform(-half, half, int(empty.sum()))
    return est, A


def analytic_conditional_probs(dphi, theta, V, n_photon=1):
    c = V * np.cos(n_photon * dphi + theta)
    return (1 + c) / 2, (1 - c) / 2
