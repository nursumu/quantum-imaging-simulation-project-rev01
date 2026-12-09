"""Channel 4 - classical differential interference contrast (DIC).

Sheared fields (shear s along x, exact Fourier sub-pixel shift), each imaged
through the same finite-NA pupil:
   a = h * t(r + s/2),   b = h * t(r - s/2)
Two output ports, phase offset theta (bias), visibility V:
   I_± = (|a|^2 + |b|^2)/4 ± V Re(a b* e^{i theta}) / 2
For |a| = |b| = sqrt(T):  I_± = (T/2)[1 ± V cos(dphi + theta)],
   dphi(r) = phi(r + s/2) - phi(r - s/2).
Dose: each photon crosses the sample once; the dose is split equally over the
phase-offset settings (all settings counted in the sample dose and time).
Phase drift: each setting gets theta + eps, eps ~ N(0, sigma_drift), unknown
to the estimator.
"""
from __future__ import annotations

import numpy as np

from calculations.optical_propagation import coherent_image, fourier_shift, bin_pixels
from calculations.detector_model import noise_levels
from calculations.phase_estimation import ml_phase
from experiments.accounting import Accounting


def dic_fields(ph, cfg, shear_um=None):
    o = cfg.optics
    s = cfg.shear_um if shear_um is None else shear_um
    b = o.det_bin
    tp = fourier_shift(ph["t"], -s / 2, 0.0, ph["dx"])  # t(r + s/2)
    tm = fourier_shift(ph["t"], +s / 2, 0.0, ph["dx"])  # t(r - s/2)
    a = coherent_image(tp, ph["dx"], o.wavelength_um, o.na)
    bb = coherent_image(tm, ph["dx"], o.wavelength_um, o.na)
    phi_p = fourier_shift(ph["phi"], -s / 2, 0.0, ph["dx"])
    phi_m = fourier_shift(ph["phi"], +s / 2, 0.0, ph["dx"])
    dphi = phi_p - phi_m
    k = b * b
    return dict(
        a=a, b=bb, dphi_hr=dphi,
        truth_dphi=bin_pixels(dphi, b) / k,
        S1=bin_pixels((np.abs(a) ** 2 + np.abs(bb) ** 2) / 2, b) / k,
        X1=bin_pixels(a * bb.conj(), b) / k,
        S2=bin_pixels((np.abs(a) ** 4 + np.abs(bb) ** 4) / 2, b) / k,
        X2=bin_pixels((a * bb.conj()) ** 2, b) / k,
        shear_um=s,
    )


def prepare(ph, cfg, fields=None):
    f = fields or dic_fields(ph, cfg)
    n_set = len(cfg.phase_offsets)
    n = cfg.dose / (cfg.optics.det_n**2 * n_set)  # photons / pixel / setting
    return dict(fields=f, n=n, n_set=n_set)


def acquire(prep, ph, cfg, rng, roi=None):
    nz = cfg.noise
    eta, V = nz.eta, nz.visibility_classical
    f = prep["fields"]
    n, ns = prep["n"], prep["n_set"]
    thetas = np.asarray(cfg.phase_offsets)
    drift = rng.normal(0, nz.phase_drift_rad, ns) if nz.phase_drift_rad > 0 else np.zeros(ns)
    lv = noise_levels(nz, eta * n / 2, cfg.acq_time_s / ns)
    e = lv.mean_extra
    shape = f["S1"].shape
    Np = np.empty((ns,) + shape)
    Nm = np.empty((ns,) + shape)
    for j, th in enumerate(thetas + drift):
        inter = V * np.real(f["X1"] * np.exp(1j * th)) / 2
        mup = eta * n * (f["S1"] / 2 + inter)
        mum = eta * n * (f["S1"] / 2 - inter)
        Np[j] = rng.poisson(np.clip(mup, 0, None) + e)
        Nm[j] = rng.poisson(np.clip(mum, 0, None) + e)
        if lv.readout_e > 0:
            Np[j] += rng.normal(0, lv.readout_e, shape)
            Nm[j] += rng.normal(0, lv.readout_e, shape)
    mask = np.ones(shape, bool) if roi is None else roi
    est = np.full(shape, np.nan)
    Ahat = np.full(shape, np.nan)
    dp, A = ml_phase(Np[:, mask], Nm[:, mask], thetas, V, e, e, n_photon=1, rng=rng)
    est[mask] = dp
    Ahat[mask] = A
    acc = accounting(prep, ph, cfg, lv, Np.sum() + Nm.sum())
    return dict(Np=Np, Nm=Nm, dphi_hat=est, A_hat=Ahat, drift=drift, extra=e, accounting=acc,
                dic_image=(Np[0] - Nm[0]) / np.clip(Np[0] + Nm[0], 1, None))


def accounting(prep, ph, cfg, lv, recorded):
    n_grid = ph["n"]
    eta = cfg.noise.eta
    per_pt = cfg.dose / n_grid**2
    collected = prep["n"] * prep["n_set"] * prep["fields"]["S1"].sum()
    a = Accounting(channel="Ch4 classical DIC", acq_time_s=cfg.acq_time_s)
    a.source_photons = a.sample_incident = cfg.dose
    a.sample_absorbed = per_pt * ph["A"].sum()
    a.sample_scattered = per_pt * ph["S"].sum()
    a.transmitted = per_pt * ph["T"].sum()
    a.lost_optics = a.transmitted - collected
    a.detected_signal = eta * collected
    a.lost_detector = (1 - eta) * collected
    a.background_counts = lv.bg_per_px * prep["fields"]["S1"].size * 2 * prep["n_set"]
    a.dark_counts = lv.dark_per_px * prep["fields"]["S1"].size * 2 * prep["n_set"]
    a.recorded_counts = float(recorded)
    a.settings = prep["n_set"]
    return a
