"""Scalar coherent propagation: Angular Spectrum Method (ASM) and finite-NA imaging.

U_z = F^-1[ F(U_0) H(fx, fy, z) ],  H = exp(i k_z z),
k_z = sqrt(k^2 - (2 pi fx)^2 - (2 pi fy)^2).

Evanescent components (k^2 < kx^2 + ky^2) get imaginary k_z and decay as
exp(-|k_z| z); with `drop_evanescent=True` they are zeroed (far-field limit).

Finite-NA coherent imaging (unit magnification, 4f, aberration-free):
U_img = F^-1[ F(U_0) P(f) H_defocus ],  P = 1 for |f| <= NA / lambda.
This is a coherent transfer of the *field*, not a convolution of object
intensity with an intensity PSF.

Assumptions: scalar optics, thin sample (projection approximation), periodic
boundaries of the FFT (the phantom is padded by background inside the FOV).
"""
from __future__ import annotations

import numpy as np


def freq_grid(n: int, dx: float):
    f = np.fft.fftfreq(n, d=dx)
    fx, fy = np.meshgrid(f, f, indexing="xy")
    return fx, fy


def asm_transfer(n: int, dx: float, wavelength: float, z: float,
                 drop_evanescent: bool = False) -> np.ndarray:
    """ASM transfer function H(fx, fy, z) on an FFT-ordered grid."""
    fx, fy = freq_grid(n, dx)
    k = 2 * np.pi / wavelength
    kz2 = k**2 - (2 * np.pi * fx) ** 2 - (2 * np.pi * fy) ** 2
    kz = np.sqrt(kz2.astype(complex))  # imaginary for evanescent -> decay
    H = np.exp(1j * kz * z)
    if drop_evanescent:
        H = np.where(kz2 >= 0, H, 0.0)
    return H


def asm_propagate(u0: np.ndarray, dx: float, wavelength: float, z: float,
                  drop_evanescent: bool = False) -> np.ndarray:
    H = asm_transfer(u0.shape[0], dx, wavelength, z, drop_evanescent)
    return np.fft.ifft2(np.fft.fft2(u0) * H)


def pupil(n: int, dx: float, wavelength: float, na: float) -> np.ndarray:
    fx, fy = freq_grid(n, dx)
    return (np.hypot(fx, fy) <= na / wavelength).astype(float)


def coherent_image(u0: np.ndarray, dx: float, wavelength: float, na: float,
                   defocus_um: float = 0.0) -> np.ndarray:
    """Image-plane field of a finite-NA coherent imaging system."""
    n = u0.shape[0]
    T = pupil(n, dx, wavelength, na)
    if defocus_um != 0.0:
        T = T * asm_transfer(n, dx, wavelength, defocus_um, drop_evanescent=True)
    return np.fft.ifft2(np.fft.fft2(u0) * T)


def intensity_psf(n: int, dx: float, wavelength: float, na: float) -> np.ndarray:
    """|h|^2 for the same pupil, normalised to unit sum (centred)."""
    h = np.fft.fftshift(np.fft.ifft2(pupil(n, dx, wavelength, na)))
    p = np.abs(h) ** 2
    return p / p.sum()


def fourier_shift(a: np.ndarray, sx_um: float, sy_um: float, dx: float) -> np.ndarray:
    """Exact band-limited sub-pixel shift a(r - s) via the Fourier shift theorem."""
    fx, fy = freq_grid(a.shape[0], dx)
    ph = np.exp(-2j * np.pi * (fx * sx_um + fy * sy_um))
    out = np.fft.ifft2(np.fft.fft2(a) * ph)
    return out if np.iscomplexobj(a) else out.real


def bin_pixels(a: np.ndarray, b: int) -> np.ndarray:
    """Integrate (sum) over b x b blocks: finite detector pixel integration."""
    n = a.shape[0] // b
    return a[: n * b, : n * b].reshape(n, b, n, b).sum(axis=(1, 3))


def fourier_downsample(u: np.ndarray, m: int) -> np.ndarray:
    """Band-limited resampling of a field from n x n to m x m (same FOV).
    Exact when the field's spectrum is contained in the m-point band."""
    n = u.shape[0]
    U = np.fft.fftshift(np.fft.fft2(u))
    c = n // 2
    h = m // 2
    Uc = U[c - h:c - h + m, c - h:c - h + m]
    return np.fft.ifft2(np.fft.ifftshift(Uc)) * (m * m) / (n * n)
