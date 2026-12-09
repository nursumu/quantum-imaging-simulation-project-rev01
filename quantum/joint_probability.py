"""Biphoton propagation and joint detection probabilities.

Two complementary, cross-validated computations (memory-aware, Part XIV-26):

1. Heralded signal marginal at full resolution (256^2 or 512^2) without any
   4-D tensor: the reduced signal state is a Gaussian Schell-model source,
   J(r1, r2) = sqrt(I0(r1) I0(r2)) mu(r1 - r2), mu Gaussian with width l.
   Writing mu(D) = sum_q S(q) exp(i 2 pi q.D) (S >= 0, Gaussian) gives an exact
   incoherent sum of tilted coherent fields:
       I(rho) = sum_q S(q) | F^-1[ F(sqrt(I0) t e^{i 2 pi q.r}) P ] |^2
   The q-sum is truncated at a declared captured weight (default 0.999).

2. Full joint amplitude on a reduced 64 x 64 grid per photon
   (64^4 complex128 = 268 MB), used for coincidence maps when BOTH photons
   cross the sample, for event-level records (centroid analysis), and for
   validating (1). Psi_out = (H x H)[ t_s t_i Psi ], P = |Psi_out|^2.
   The amplitude is band-limited by the pupil (NA/lambda = 0.49 um^-1 <
   Nyquist 0.625 um^-1 at 0.8 um sampling); the joint is point-sampled at the
   detector-pixel centres (documented approximation).
"""
from __future__ import annotations

import numpy as np

from calculations.optical_propagation import pupil, intensity_psf, fourier_downsample
from quantum.biphoton_state import BiphotonParams, gsm_parameters, envelope_2d, psi_1d


def _tilt_weights(n, fov, ell, frac):
    q = np.fft.fftfreq(n, d=fov / n)
    QX, QY = np.meshgrid(q, q, indexing="xy")
    S = np.exp(-2 * np.pi**2 * ell**2 * (QX**2 + QY**2))
    S = S / S.sum()
    order = np.argsort(S.ravel())[::-1]
    cs = np.cumsum(S.ravel()[order])
    m = int(np.searchsorted(cs, frac) + 1)
    sel = order[:m]
    iy, ix = np.unravel_index(sel, S.shape)
    return iy, ix, S.ravel()[sel], float(cs[m - 1])


def gsm_marginal(t, fov, wavelength, na, p: BiphotonParams, frac=0.999, envelope=None):
    """Signal-photon detection probability density (per pair, per grid point)
    after the sample and a finite-NA imaging system. Sum = transmitted-and-collected
    probability. Returns (I, info)."""
    n = t.shape[0]
    dx = fov / n
    _, ell = gsm_parameters(p)
    I0 = envelope_2d(n, fov, p) if envelope is None else envelope
    f = np.sqrt(I0) * t
    F = np.fft.fft2(f)
    P = pupil(n, dx, wavelength, na)
    iy, ix, w, captured = _tilt_weights(n, fov, ell, frac)
    I = np.zeros((n, n))
    for a, b, ww in zip(iy, ix, w):
        Fs = np.roll(F, (a, b), axis=(0, 1))  # spectrum of f * exp(i 2pi q.r)
        I += ww * np.abs(np.fft.ifft2(Fs * P)) ** 2
    I /= captured  # renormalise truncated source spectrum
    return I, dict(n_tilts=int(w.size), captured_weight=captured, coherence_len_um=ell)


def both_marginal(t, fov, wavelength, na, p: BiphotonParams, frac=0.999):
    """Signal coincidence marginal (idler array summed) when BOTH photons cross
    the sample, at full resolution. Tracing out the idler (assumed fully
    collected, Q = 1) gives an effective signal state
        J_eff(r1, r2) = J_GSM(r1, r2) T_eff((r1 + r2)/2),
        T_eff = T convolved with a Gaussian of std sigma_e = 1/(2 sqrt(a + b))
    (exact for the double-Gaussian state up to a coordinate scale
    s = (b - a)/(a + b) ~ 1, neglected). The midpoint factor is factorised as
    sqrt(T_eff(r1) T_eff(r2)) (slowly-varying approximation), giving the same
    tilt sum as gsm_marginal with field sqrt(I0) t sqrt(T_eff).
    Validated against the exact 4-D computation (validation/test_quantum.py)."""
    n = t.shape[0]
    dx = fov / n
    a = 1 / (16 * p.sigma_p_um**2)
    b = 1 / (4 * p.sigma_c_um**2)
    se = 1 / (2 * np.sqrt(a + b))
    x = (np.arange(n) - n / 2) * dx  # kernel centred on index n/2 (ifftshift)
    X, Y = np.meshgrid(x, x)
    g = np.exp(-(X**2 + Y**2) / (2 * se**2))
    g /= g.sum()
    T = np.abs(t) ** 2
    Teff = np.clip(np.fft.ifft2(np.fft.fft2(T) * np.fft.fft2(np.fft.ifftshift(g))).real, 0, None)
    I0 = envelope_2d(n, fov, p) * Teff
    return gsm_marginal(t, fov, wavelength, na, p, frac=frac, envelope=I0)


def both_exact_small(t, fov, wavelength, na, p: BiphotonParams, idler_pupil=True):
    """Exact 4-D reference for the 'both' coincidence marginal (small grids only)."""
    n = t.shape[0]
    P = joint_reduced(None, fov, wavelength, na, p, m=n, both=True, t_override=t,
                      idler_pupil=idler_pupil)
    return P.sum(1).reshape(n, n)


def partially_coherent_exact(t, fov, wavelength, na, p: BiphotonParams):
    """Brute-force reference for small grids: I = diag(H D J D^H H^H),
    J = J_x (x) J_y from the discretised state (validation only, n <= 32)."""
    n = t.shape[0]
    dx = fov / n
    psi = psi_1d(n, fov, p)
    Jx = psi @ psi.conj().T
    J = np.kron(Jx, Jx)  # index (y, x) row-major
    P = pupil(n, dx, wavelength, na)
    # coherent imaging matrix H acting on flattened (y, x) fields
    eye = np.eye(n * n).reshape(n * n, n, n)
    H = np.fft.ifft2(np.fft.fft2(eye) * P).reshape(n * n, n * n).T
    D = t.ravel()
    M = H * D[None, :]
    I = np.einsum("ij,jk,ik->i", M, J, M.conj()).real
    return I.reshape(n, n)


def joint_reduced(t_full, fov, wavelength, na, p: BiphotonParams, m=64, both=True,
                  t_override=None, idler_pupil=True):
    """Joint detection probability P[ks, ki] on an m x m grid per photon.
    both=True: both photons cross the sample; False: idler bypasses it (heralded)."""
    t = fourier_downsample(t_full, m) if t_override is None else t_override
    psi = psi_1d(m, fov, p)  # x and y factors identical
    Psi = psi[:, None, :, None] * psi[None, :, None, :]  # (ys, xs, yi, xi)
    Psi = Psi * t[:, :, None, None]
    if both:
        Psi = Psi * t[None, None, :, :]
    Pp = pupil(m, fov / m, wavelength, na)
    Psi = np.fft.ifft2(np.fft.fft2(Psi, axes=(0, 1)) * Pp[:, :, None, None], axes=(0, 1))
    if idler_pupil:
        Psi = np.fft.ifft2(np.fft.fft2(Psi, axes=(2, 3)) * Pp[None, None, :, :], axes=(2, 3))
    P = (np.abs(Psi) ** 2).reshape(m * m, m * m)
    del Psi
    return P


def separable_marginal(T, fov, wavelength, na, p: BiphotonParams, both=True):
    """Correlated-separable control (classical mixture, same |psi|^2 position
    correlations, no two-photon coherence): incoherent imaging.
    Returns signal coincidence density per pair (idler bucket)."""
    n = T.shape[0]
    dx = fov / n
    I0 = envelope_2d(n, fov, p)
    psf = intensity_psf(n, dx, wavelength, na)
    otf = np.fft.fft2(np.fft.ifftshift(psf))
    if both:
        x = (np.arange(n) - n / 2) * dx
        X, Y = np.meshgrid(x, x)
        g = np.exp(-(X**2 + Y**2) / (2 * p.sigma_c_um**2))
        g = g / g.sum()
        Tg = np.fft.ifft2(np.fft.fft2(T) * np.fft.fft2(np.fft.ifftshift(g))).real
        obj = I0 * T * Tg
    else:
        obj = I0 * T
    return np.fft.ifft2(np.fft.fft2(obj) * otf).real


def product_marginal(t, fov, wavelength, na, p: BiphotonParams, both=True):
    """Uncorrelated (Schmidt rank 1) control: each photon in the coherent
    envelope mode sqrt(I0). Coincidence marginal = I_s(rho) * P_i(collected)."""
    n = t.shape[0]
    dx = fov / n
    I0 = envelope_2d(n, fov, p)
    P = pupil(n, dx, wavelength, na)
    Is = np.abs(np.fft.ifft2(np.fft.fft2(np.sqrt(I0) * t) * P)) ** 2
    if both:
        Ii = Is.sum()
    else:
        Ii = (np.abs(np.fft.ifft2(np.fft.fft2(np.sqrt(I0)) * P)) ** 2).sum()
    return Is * Ii


def sample_events(P, n_events, rng):
    """Draw pair-detection events (ks, ki flat pixel indices) from P (normalised)."""
    flat = P.ravel()
    cdf = np.cumsum(flat)
    cdf /= cdf[-1]
    u = rng.random(n_events)
    idx = np.searchsorted(cdf, u)
    m2 = P.shape[0]
    return idx // m2, idx % m2
