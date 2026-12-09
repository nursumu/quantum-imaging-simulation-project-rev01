"""Centroid and conditional-position analysis of two-photon event records (H3).

All estimators use the SAME event records, drawn from the joint detection
probability P[k1, k2] of the 'both' QMC architecture (64 x 64 detector grid
per photon). Every rejected event — and the photons and time it cost — stays
in the books.

  A  full joint: both photon positions histogrammed          (contrast ~ T^2)
  B  relative-position selection |r1 - r2| < delta, binned at the centroid
  C  centroid of all two-photon events  X = (x1 + x2)/2, Y = (y1 + y2)/2
  D  two-photon-only centroid (identical records to C; listed separately because
     E adds single-photon events)
  E  single-photon-inclusive: C combined with single-photon events left after
     detector loss (contrast ~ T). Per-pixel combination weights p^2 * counts
     (inverse Poisson Fisher variance for lambda ∝ T^p): p = 2 for pairs,
     p = 1 for singles.

Integer pixel arithmetic: centroid pixel = floor((i1 + i2)/2) per axis, used
identically for the event records and for the calibration expectation maps.
Calibration maps (blank sample) are computed exactly from the blank joint P0.
"""
from __future__ import annotations

import numpy as np

from quantum.joint_probability import sample_events


def _xy(idx, m):
    return idx % m, idx // m


def simulate_records(P, n_pairs, eta, rng, m):
    p_tc = float(P.sum())
    n_tc = rng.binomial(int(n_pairs), min(p_tc, 1.0))
    k1, k2 = sample_events(P / p_tc, n_tc, rng)
    d1 = rng.random(n_tc) < eta
    d2 = rng.random(n_tc) < eta
    both = d1 & d2
    return dict(k1=k1[both], k2=k2[both], single=np.concatenate([k1[d1 & ~d2], k2[d2 & ~d1]]),
                n_pairs=int(n_pairs), n_tc=int(n_tc), n_two=int(both.sum()),
                n_one=int((d1 ^ d2).sum()), n_zero=int(n_pairs - both.sum() - (d1 ^ d2).sum()), m=m)


def _maps_from(k1, k2, w, m, pitch, delta):
    x1, y1 = _xy(k1, m)
    x2, y2 = _xy(k2, m)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    rel = np.hypot((x1 - x2) * pitch, (y1 - y2) * pitch)
    acc = rel < delta
    A = np.bincount(k1, w, m * m) + np.bincount(k2, w, m * m)
    C = np.bincount(cy * m + cx, w, m * m)
    B = np.bincount((cy * m + cx)[acc], None if w is None else w[acc], m * m)
    return dict(A=A.reshape(m, m), B=B.reshape(m, m), C=C.reshape(m, m)), rel, acc


def event_maps(rec, pitch, delta):
    m = rec["m"]
    maps, rel, acc = _maps_from(rec["k1"], rec["k2"], None, m, pitch, delta)
    maps["S"] = np.bincount(rec["single"], minlength=m * m).reshape(m, m).astype(float)
    return maps, rel, acc


def expected_maps(P, pitch, delta, chunk=256):
    """Exact per-pair expectation maps (before eta) for A, B, C plus the marginals."""
    m2 = P.shape[0]
    m = int(round(np.sqrt(m2)))
    out = dict(A=np.zeros((m, m)), B=np.zeros((m, m)), C=np.zeros((m, m)))
    ki_all = np.arange(m2)
    for s in range(0, m2, chunk):
        ks = np.arange(s, min(s + chunk, m2))
        K1 = np.repeat(ks, m2)
        K2 = np.tile(ki_all, ks.size)
        w = P[ks].ravel()
        mp, _, _ = _maps_from(K1, K2, w, m, pitch, delta)
        for k in out:
            out[k] += mp[k]
    out["marg"] = (P.sum(1) + P.sum(0)).reshape(m, m)
    return out


def reconstruct_all(maps, exp_s, exp0, n_pairs, eta):
    """T estimates for A-E. exp0: blank expectation maps."""
    eps = 1e-12
    est = {}
    for k in ("A", "B", "C"):
        lam0 = n_pairs * eta**2 * exp0[k]
        est[k] = np.sqrt(np.clip(maps[k] / np.clip(lam0, eps, None), 0, None))
    est["D"] = est["C"].copy()
    lamS0 = n_pairs * eta * (1 - eta) * exp0["marg"]
    TS = np.clip(maps["S"] / np.clip(lamS0, eps, None), 0, None)
    wC, wS = 4 * maps["C"], maps["S"]
    est["E"] = np.where(wC + wS > 0, (wC * est["C"] + wS * TS) / np.clip(wC + wS, eps, None), est["C"])
    est["S_only"] = TS
    return est
