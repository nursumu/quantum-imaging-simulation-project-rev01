"""Channel 1 - classical coherent intensity imaging.

Forward model: U_in = 1 (plane wave, |U_in|^2 normalised to the photon budget)
  U_0 = U_in t,  U_img = F^-1[F(U_0) P],  I = |U_img|^2
Detector: pixel integration (bin b x b), mu_k = eta n_px I_rel,k,
  N_k ~ Poisson(mu_k + bg + dark) (+ readout for cameras).
Estimator (unbiased for the image-plane intensity):
  T_hat_k = (N_k - <bg + dark>) / (eta n_px)
"""
from __future__ import annotations

import numpy as np

from calculations.optical_propagation import coherent_image, bin_pixels
from calculations.detector_model import noise_levels, detect
from experiments.accounting import Accounting


def prepare(ph: dict, cfg) -> dict:
    o = cfg.optics
    b = o.det_bin
    U0 = ph["t"]
    U_img = coherent_image(U0, ph["dx"], o.wavelength_um, o.na)
    I = np.abs(U_img) ** 2
    I_rel = bin_pixels(I, b) / b**2
    n_px = cfg.dose / o.det_n**2
    truth_T = bin_pixels(ph["T"], b) / b**2
    return dict(U_in=np.ones_like(U0), U0=U0, U_img=U_img, I=I, I_rel=I_rel,
                n_px=n_px, truth_T=truth_T)


def acquire(prep: dict, ph: dict, cfg, rng) -> dict:
    o, nz = cfg.optics, cfg.noise
    eta = nz.eta
    mu = eta * prep["n_px"] * prep["I_rel"]
    lv = noise_levels(nz, eta * prep["n_px"], cfg.acq_time_s)
    counts = detect(mu, lv, rng)
    T_hat = (counts - lv.mean_extra) / (eta * prep["n_px"])
    acc = accounting(prep, ph, cfg, lv, counts)
    return dict(counts=counts, mu=mu, T_hat=T_hat, levels=lv, accounting=acc)


def accounting(prep, ph, cfg, lv, counts=None) -> Accounting:
    n = ph["n"]
    per_pt = cfg.dose / n**2
    eta = cfg.noise.eta
    transmitted = per_pt * ph["T"].sum()
    collected = prep["n_px"] * prep["I_rel"].sum()
    a = Accounting(channel="Ch1 coherent", acq_time_s=cfg.acq_time_s)
    a.source_photons = cfg.dose
    a.sample_incident = cfg.dose
    a.sample_absorbed = per_pt * ph["A"].sum()
    a.sample_scattered = per_pt * ph["S"].sum()
    a.transmitted = transmitted
    a.lost_optics = transmitted - collected
    a.lost_detector = collected * (1 - eta)
    a.detected_signal = collected * eta
    a.background_counts = lv.bg_per_px * prep["I_rel"].size
    a.dark_counts = lv.dark_per_px * prep["I_rel"].size
    if counts is not None:
        a.recorded_counts = float(counts.sum())
    peak_rate = (eta * prep["n_px"] * prep["I_rel"].max() + lv.mean_extra) / cfg.acq_time_s
    a.check_rate(peak_rate, cfg.max_pixel_rate, "detector pixel rate")
    return a
