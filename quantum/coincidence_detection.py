"""Coincidence-counting model.

Convention: the coincidence window Delta_t is the FULL width; a pair of clicks
with |t_s - t_i| <= Delta_t / 2 is a coincidence.
* True-coincidence window efficiency with independent Gaussian jitter sigma_j
  on each detector (relative delay std sqrt(2) sigma_j):
      f_w = erf( (Delta_t/2) / (2 sigma_j) )
* Accidental rate for independent Poissonian singles R_s, R_i (singles include
  photons from other pairs, background and dark counts, so multi-pair
  accidentals are included):  R_acc ≈ R_s R_i Delta_t   (valid for R Delta_t << 1)
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf


def window_efficiency(window_ns, jitter_ns):
    if jitter_ns <= 0:
        return 1.0
    return float(erf((window_ns / 2) / (2 * jitter_ns)))


def accidental_rate(R_s, R_i, window_ns):
    return R_s * R_i * window_ns * 1e-9


def simulate_time_tags(pair_rate, eta_s, eta_i, bg_s, bg_i, T, window_ns, jitter_ns, rng):
    """Event-level time-tag simulation (used to validate the analytic rates).
    Rates in 1/s, T in s. Returns dict of counted true/accidental coincidences."""
    n_pairs = rng.poisson(pair_rate * T)
    t_pair = rng.uniform(0, T, n_pairs)
    det_s = rng.random(n_pairs) < eta_s
    det_i = rng.random(n_pairs) < eta_i
    js = rng.normal(0, jitter_ns * 1e-9, n_pairs)
    ji = rng.normal(0, jitter_ns * 1e-9, n_pairs)
    ts_pair = t_pair[det_s] + js[det_s]
    ti_pair = t_pair[det_i] + ji[det_i]
    id_s = np.nonzero(det_s)[0]
    id_i = np.nonzero(det_i)[0]
    ts_bg = rng.uniform(0, T, rng.poisson(bg_s * T))
    ti_bg = rng.uniform(0, T, rng.poisson(bg_i * T))
    ts = np.concatenate([ts_pair, ts_bg])
    ti = np.concatenate([ti_pair, ti_bg])
    lab_s = np.concatenate([id_s, -1 - np.arange(ts_bg.size)])
    lab_i = np.concatenate([id_i, -10**12 - np.arange(ti_bg.size)])
    os_, oi = np.argsort(ts), np.argsort(ti)
    ts, lab_s, ti, lab_i = ts[os_], lab_s[os_], ti[oi], lab_i[oi]
    half = window_ns * 1e-9 / 2
    lo = np.searchsorted(ti, ts - half, "left")
    hi = np.searchsorted(ti, ts + half, "right")
    true_c = 0
    acc_c = 0
    for k in range(ts.size):
        for j in range(lo[k], hi[k]):
            if lab_i[j] == lab_s[k]:
                true_c += 1
            else:
                acc_c += 1
    R_s = ts.size / T
    R_i = ti.size / T
    return dict(true=true_c, accidental=acc_c, R_s=R_s, R_i=R_i,
                acc_pred=accidental_rate(R_s, R_i, window_ns) * T,
                true_pred=pair_rate * T * eta_s * eta_i * window_efficiency(window_ns, jitter_ns))
