"""Channel 2 - classical correlated two-beam control (pseudo-thermal light).

Source: a coherent beam with a common positive random intensity modulation
  m_f(k) = (1 - c) + c s_f(k),   s_f = |speckle|^2,  <s> = 1, Var(s) = 1
(fully developed speckle, exponential statistics, transverse correlation
length l_c), copied by a beam splitter into a signal arm (through the sample)
and a reference arm (no sample). c = 0 is the no-fluctuation control.

Physical constraint respected: the two arms are classical copies of the same
intensity, so g2_sr <= sqrt(g2_ss g2_rr) (Cauchy-Schwarz) holds by construction.

Approximation (documented): speckle grains >= optical resolution, so the
illumination is locally uniform and the image is m_f(k) * I_rel(k).

Detection, frame f, pixel k:  N_s ~ Poisson(eta n0 m_f I_rel + extra),
                               N_r ~ Poisson(eta n0 m_f + extra)
Estimators:
  ratio (differential):  T_hat = (sum_f N_s - F extra) / (sum_f N_r - F extra)
  covariance:            T_hat = Cov_f(N_s, N_r) / <Var_f(N_r) - <N_r> - ro^2>_pixels
"""
from __future__ import annotations

import numpy as np

from calculations.detector_model import noise_levels, NoiseLevels
from experiments.accounting import Accounting


def speckle_frames(n_frames, n, corr_len_px, rng):
    """Unit-mean exponential speckle with Gaussian correlation length (pixels)."""
    f = np.fft.fftfreq(n)
    FX, FY = np.meshgrid(f, f)
    filt = np.exp(-(FX**2 + FY**2) * (np.pi * corr_len_px) ** 2)
    z = rng.normal(size=(n_frames, n, n)) + 1j * rng.normal(size=(n_frames, n, n))
    e = np.fft.ifft2(np.fft.fft2(z) * filt)
    s = np.abs(e) ** 2
    return s / s.mean(axis=(1, 2), keepdims=True)


def prepare(ph, cfg, ch1_prep) -> dict:
    o = cfg.optics
    F = cfg.corr_frames
    n0 = cfg.dose / (F * o.det_n**2)
    return dict(I_rel=ch1_prep["I_rel"], truth_T=ch1_prep["truth_T"], n0=n0, F=F)


def acquire(prep, ph, cfg, rng, corr_len_um=2.0) -> dict:
    o, nz = cfg.optics, cfg.noise
    eta, F, n0, c = nz.eta, prep["F"], prep["n0"], cfg.corr_contrast
    n = o.det_n
    s = speckle_frames(F, n, corr_len_um / o.det_pixel_um, rng) if c > 0 else np.ones((F, n, n))
    m = (1 - c) + c * s
    lv_frame = noise_levels(nz, eta * n0, cfg.acq_time_s / F)
    extra = lv_frame.mean_extra
    ro = lv_frame.readout_e
    mu_s = eta * n0 * m * prep["I_rel"][None]
    mu_r = eta * n0 * m
    Ns = rng.poisson(mu_s + extra).astype(float)
    Nr = rng.poisson(mu_r + extra).astype(float)
    if ro > 0:
        Ns += rng.normal(0, ro, Ns.shape)
        Nr += rng.normal(0, ro, Nr.shape)
    # denominator floored at one count: avoids division by ~0 at very low flux
    T_ratio = (Ns.sum(0) - F * extra) / np.clip(Nr.sum(0) - F * extra, 1.0, None)
    dNs = Ns - Ns.mean(0)
    dNr = Nr - Nr.mean(0)
    cov = (dNs * dNr).sum(0) / (F - 1)
    denom = np.mean(Nr.var(0, ddof=1) - Nr.mean(0) - ro**2)
    cov_valid = c > 0 and denom > 0
    T_cov = cov / denom if cov_valid else np.full_like(cov, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        g2_sr = np.mean(Ns * Nr, 0) / (Ns.mean(0) * Nr.mean(0))
    lv_tot = NoiseLevels(lv_frame.bg_per_px * F, lv_frame.dark_per_px * F, ro, F)
    acc = accounting(prep, ph, cfg, lv_tot, Ns.sum())
    return dict(Ns=Ns, Nr=Nr, m=m, T_hat=T_ratio, T_ratio=T_ratio, T_cov=T_cov, cov=cov,
                cov_valid=cov_valid, g2_sr=g2_sr, levels=lv_tot, accounting=acc,
                sbr=float((eta * n0 * prep["I_rel"].mean()) / max(extra, 1e-12)))


def accounting(prep, ph, cfg, lv, recorded=None) -> Accounting:
    n = ph["n"]
    eta = cfg.noise.eta
    per_pt = cfg.dose / n**2
    collected = prep["n0"] * prep["F"] * prep["I_rel"].sum()
    transmitted = per_pt * ph["T"].sum()
    a = Accounting(channel="Ch2 classical correlated", acq_time_s=cfg.acq_time_s)
    a.sample_incident = cfg.dose
    a.reference_photons = cfg.dose  # matched single-arm intensity
    a.source_photons = 2 * cfg.dose
    a.sample_absorbed = per_pt * ph["A"].sum()
    a.sample_scattered = per_pt * ph["S"].sum()
    a.transmitted = transmitted
    a.lost_optics = transmitted - collected
    a.detected_signal = eta * collected
    a.lost_detector = (1 - eta) * collected
    a.detected_reference = eta * cfg.dose
    a.background_counts = lv.bg_per_px * prep["I_rel"].size * 2
    a.dark_counts = lv.dark_per_px * prep["I_rel"].size * 2
    a.settings = prep["F"]
    if recorded is not None:
        a.recorded_counts = float(recorded)
    return a
