"""Channel 5 - N = 2 quantum phase / DIC (path NOON state in the DIC shear arms).

State per pair: (|2,0> + e^{i 2 dphi}|0,2>)/sqrt(2) across the two sheared
paths. Each photon crosses the sample once: dose = 2 photons per pair.
Per pixel (pixel-local two-photon detection; number-resolving parity readout):
   P(both detected, ±) = eta^2 [ S2/2 ± V Re(X2 e^{i theta}) / 2 ]
   with S2 = (|a|^4 + |b|^4)/2, X2 = (a b*)^2  ->  eta^2 T^2 (1 ± V cos(2 dphi + theta))/2
The conditional law p± = [1 ± V cos(2 dphi + theta)]/2 only applies to
two-photon events. One-photon and zero-photon outcomes (probabilities 2q(1-q),
(1-q)^2 with q = eta T) are modelled and booked but carry no phase
information for an N = 2 NOON state.
Accidental coincidences from uncorrelated singles (background, dark, broken
pairs): R_+ R_- Delta_t per pixel, split evenly over the two parities.
"""
from __future__ import annotations

import numpy as np

from calculations.detector_model import noise_levels
from calculations.phase_estimation import ml_phase
from quantum.coincidence_detection import window_efficiency
from experiments.accounting import Accounting


def prepare(ph, cfg, dic_prep):
    f = dic_prep["fields"]
    ns = len(cfg.phase_offsets)
    n_p = cfg.dose / 2 / (cfg.optics.det_n**2 * ns)  # pairs / pixel / setting
    return dict(fields=f, n_p=n_p, n_set=ns)


def outcome_probs(T, eta):
    q = eta * T
    return dict(two=q * q, one=2 * q * (1 - q), zero=(1 - q) ** 2)


def acquire(prep, ph, cfg, rng, roi=None):
    nz = cfg.noise
    eta, V = nz.eta, nz.visibility_quantum
    f = prep["fields"]
    n_p, ns = prep["n_p"], prep["n_set"]
    thetas = np.asarray(cfg.phase_offsets)
    t_set = cfg.acq_time_s / ns
    fw = window_efficiency(nz.coinc_window_ns, nz.jitter_ns)
    drift = rng.normal(0, nz.phase_drift_rad, ns) if nz.phase_drift_rad > 0 else np.zeros(ns)
    # singles per port per pixel per setting (each pair delivers 2 photons, 1 per port on average)
    lv = noise_levels(nz, eta * n_p, t_set)
    singles_port = eta * n_p * f["S1"] + lv.mean_extra
    acc = singles_port**2 * nz.coinc_window_ns * 1e-9 / t_set  # R+ R- dt T
    # broken pairs (one photon lost) are already in singles_port -> included in acc
    shape = f["S1"].shape
    Np = np.empty((ns,) + shape)
    Nm = np.empty((ns,) + shape)
    for j, th in enumerate(thetas + drift):
        inter = V * np.real(f["X2"] * np.exp(1j * th)) / 2
        mup = n_p * eta**2 * fw * (f["S2"] / 2 + inter)
        mum = n_p * eta**2 * fw * (f["S2"] / 2 - inter)
        Np[j] = rng.poisson(np.clip(mup, 0, None) + acc / 2)
        Nm[j] = rng.poisson(np.clip(mum, 0, None) + acc / 2)
    mask = np.ones(shape, bool) if roi is None else roi
    est = np.full(shape, np.nan)
    dp, A = ml_phase(Np[:, mask], Nm[:, mask], thetas, V, acc[mask] / 2, acc[mask] / 2, n_photon=2, rng=rng)
    est[mask] = dp
    acct = accounting(prep, ph, cfg, lv, Np.sum() + Nm.sum(), acc, fw)
    return dict(Np=Np, Nm=Nm, dphi_hat=est, drift=drift, acc=acc, fw=fw, accounting=acct,
                outcomes=outcome_probs(f["S1"], eta))


def accounting(prep, ph, cfg, lv, recorded, acc, fw):
    n_grid = ph["n"]
    eta = cfg.noise.eta
    f = prep["fields"]
    per_pt = cfg.dose / n_grid**2
    pairs = cfg.dose / 2
    a = Accounting(channel="Ch5 quantum phase/DIC (N=2)", acq_time_s=cfg.acq_time_s)
    a.source_pairs = pairs
    a.source_photons = a.sample_incident = cfg.dose
    a.sample_absorbed = per_pt * ph["A"].sum()
    a.sample_scattered = per_pt * ph["S"].sum()
    a.transmitted = per_pt * ph["T"].sum()
    collected = 2 * prep["n_p"] * prep["n_set"] * f["S1"].sum()
    a.lost_optics = a.transmitted - collected
    a.detected_signal = eta * collected
    a.lost_detector = (1 - eta) * collected
    a.true_coincidences = float(prep["n_p"] * prep["n_set"] * eta**2 * fw * f["S2"].sum())
    a.accidental_coincidences = float(acc.sum() * prep["n_set"])
    a.background_counts = lv.bg_per_px * f["S1"].size * 2 * prep["n_set"]
    a.dark_counts = lv.dark_per_px * f["S1"].size * 2 * prep["n_set"]
    a.recorded_counts = float(recorded)
    a.settings = prep["n_set"]
    a.rejected_events = float(pairs * (1 - eta**2 * float(np.mean(f["S2"]))))
    a.notes.append("one- and zero-photon outcomes recorded but phase-insensitive for N=2 NOON")
    a.check_rate(pairs / cfg.acq_time_s, cfg.max_pair_rate, "source pair rate")
    return a
