"""Channel 3 - N = 2 biphoton coincidence microscopy (QMC).

Modes
  'both'     : balanced-path architecture, both photons of each pair cross the
               sample (signal arm and idler arm image the same field of view).
               Coincidence probability ∝ <T(r_s) T(r_i)> ≈ T^2 for strongly
               correlated pairs. Sample dose = 2 photons per pair.
  'heralded' : signal photon crosses the sample, idler goes to a bucket
               detector (herald). Sample dose = 1 photon per pair.

Detection per pair (independent arm losses):  P(both) = eta_s eta_i (x sample
transmission handled separately by the joint probability). True coincidences
also carry the window efficiency f_w. Accidentals: R_acc = R_s R_i Delta_t per
signal pixel with the idler bucket. Their mean is estimated from an
independent delayed-window measurement (Poisson, same mean) and subtracted.

Estimators
  heralded: T_hat_k = (C_k - A_k) / (N eta_s eta_i f_w C0_k)
  both    : T_hat_k = sqrt( max(C_k - A_k, 0) / (N eta^2 f_w C0_k) )
C0 = off-sample calibration marginal (sample removed; noise-free, documented).
"""
from __future__ import annotations

import numpy as np

from calculations.optical_propagation import bin_pixels
from calculations.detector_model import noise_levels
from quantum.biphoton_state import BiphotonParams, envelope_2d
from quantum.joint_probability import (gsm_marginal, both_marginal, joint_reduced,
                                       separable_marginal, product_marginal)
from quantum.coincidence_detection import window_efficiency
from experiments.accounting import Accounting


def params_from(cfg):
    return BiphotonParams(sigma_p_um=cfg.biphoton_pump_um, sigma_c_um=cfg.biphoton_sigma_um)


def prepare(ph, cfg, want_joint=False) -> dict:
    """Deterministic (noise-free) per-pair probabilities, computed once per scene."""
    o = cfg.optics
    p = params_from(cfg)
    b = o.det_bin
    m = o.det_n
    lam, na, fov = o.wavelength_um, o.na, o.fov_um
    blank = np.ones_like(ph["t"])
    # heralded / singles: GSM marginal at full resolution
    Ms, info = gsm_marginal(ph["t"], fov, lam, na, p)
    M0, _ = gsm_marginal(blank, fov, lam, na, p)
    out = dict(params=p, gsm_info=info,
               singles=bin_pixels(Ms, b), singles0=bin_pixels(M0, b),
               envelope=bin_pixels(envelope_2d(ph["n"], fov, p), b))
    out["coinc_heralded"] = out["singles"] * 1.0  # idler bucket collects all idlers
    out["coinc_heralded0"] = out["singles0"] * 1.0
    # separable / product controls (H4)
    out["sep_both"] = bin_pixels(separable_marginal(ph["T"], fov, lam, na, p, True), b)
    out["sep_both0"] = bin_pixels(separable_marginal(np.ones_like(ph["T"]), fov, lam, na, p, True), b)
    out["prod_both"] = bin_pixels(product_marginal(ph["t"], fov, lam, na, p, True), b)
    out["prod_both0"] = bin_pixels(product_marginal(blank, fov, lam, na, p, True), b)
    # both photons through the sample: full-resolution semi-analytic marginal
    Cb, _ = both_marginal(ph["t"], fov, lam, na, p)
    out["coinc_both"] = bin_pixels(Cb, b)
    out["coinc_both0"] = out["singles0"] * 1.0  # blank: T_eff = 1 -> GSM marginal
    if want_joint:
        # event-level joint on the detector grid (centroid analysis, H3)
        Pj = joint_reduced(ph["t"], fov, lam, na, p, m=m, both=True)
        out["joint"] = Pj
        out["joint_total_both"] = float(Pj.sum())
        Pj0 = joint_reduced(blank, fov, lam, na, p, m=m, both=True)
        out["joint_marg0"] = Pj0.sum(1).reshape(m, m)
        out["joint_marg"] = Pj.sum(1).reshape(m, m)
        del Pj0
    out["truth_T"] = bin_pixels(ph["T"], b) / b**2
    return out


def pairs_for_dose(cfg, mode):
    return cfg.dose / 2 if mode == "both" else cfg.dose


def acquire(prep, ph, cfg, rng, mode=None, variant="entangled") -> dict:
    """variant: 'entangled' | 'separable' | 'product' (H4 controls; 'both' mode)."""
    mode = mode or cfg.qmc_mode
    nz = cfg.noise
    eta = nz.eta
    N = pairs_for_dose(cfg, mode)
    fw = window_efficiency(nz.coinc_window_ns, nz.jitter_ns)
    if mode == "heralded":
        C, C0 = prep["coinc_heralded"], prep["coinc_heralded0"]
    elif variant == "separable":
        C, C0 = prep["sep_both"], prep["sep_both0"]
    elif variant == "product":
        C, C0 = prep["prod_both"], prep["prod_both0"]
    else:
        C, C0 = prep["coinc_both"], prep["coinc_both0"]
    T = cfg.acq_time_s
    # singles (signal array per pixel, idler: bucket or array summed)
    singles_sig = eta * N * prep["singles"]
    ref_level = eta * N * prep["singles0"].mean()
    lv = noise_levels(nz, ref_level, T)
    extra = lv.mean_extra
    n_pix = prep["singles"].size
    idler_singles = eta * N * (prep["singles"].sum() if mode == "both" else 1.0) + extra * n_pix
    R_s = (singles_sig + extra) / T
    R_i = idler_singles / T
    acc_mean = R_s * R_i * nz.coinc_window_ns * 1e-9 * T
    true_mean = N * eta * eta * fw * C
    Cm = rng.poisson(true_mean + acc_mean).astype(float)
    Am = rng.poisson(acc_mean).astype(float)  # independent delayed-window estimate
    norm = N * eta * eta * fw * C0
    raw = (Cm - Am) / norm
    T_hat = raw if mode == "heralded" else np.sqrt(np.clip(raw, 0, None))
    acc = accounting(prep, ph, cfg, mode, N, true_mean, acc_mean, lv, Cm)
    mean_pairs_window = cfg.dose / T * nz.coinc_window_ns * 1e-9
    return dict(coinc=Cm, acc_est=Am, true_mean=true_mean, acc_mean=acc_mean, T_hat=T_hat,
                raw_ratio=raw, singles=rng.poisson(singles_sig + extra), fw=fw,
                car=float(true_mean.sum() / max(acc_mean.sum(), 1e-300)),
                mean_pairs_per_window=mean_pairs_window, accounting=acc, mode=mode,
                variant=variant, N_pairs=N)


def accounting(prep, ph, cfg, mode, N, true_mean, acc_mean, lv, Cm) -> Accounting:
    n = ph["n"]
    eta = cfg.noise.eta
    env = envelope_2d(n, cfg.optics.fov_um, prep["params"])
    n_cross = 2 if mode == "both" else 1
    a = Accounting(channel=f"Ch3 QMC ({mode})", acq_time_s=cfg.acq_time_s)
    a.source_pairs = N
    a.source_photons = 2 * N
    a.sample_incident = n_cross * N
    a.sample_absorbed = n_cross * N * float((env * ph["A"]).sum())
    a.sample_scattered = n_cross * N * float((env * ph["S"]).sum())
    a.transmitted = n_cross * N * float((env * ph["T"]).sum())
    a.reference_photons = 0 if mode == "both" else N
    collected_s = N * float(prep["singles"].sum())
    a.lost_optics = N * float((env * ph["T"]).sum()) - collected_s
    a.detected_signal = eta * collected_s
    a.lost_detector = (1 - eta) * collected_s
    a.detected_reference = eta * N if mode == "heralded" else eta * collected_s
    a.true_coincidences = float(true_mean.sum())
    a.accidental_coincidences = float(acc_mean.sum())
    a.background_counts = lv.bg_per_px * prep["singles"].size * 2
    a.dark_counts = lv.dark_per_px * prep["singles"].size * 2
    a.recorded_counts = float(Cm.sum())
    a.calibration_photons = float("nan")
    a.notes.append("calibration marginal C0 assumed measured off-sample with negligible noise")
    a.check_rate(N / cfg.acq_time_s, cfg.max_pair_rate, "source pair rate")
    mu_win = N / cfg.acq_time_s * cfg.noise.coinc_window_ns * 1e-9
    if mu_win > 0.1:
        a.notes.append(f"multi-pair regime: {mu_win:.2g} pairs per window")
    return a
