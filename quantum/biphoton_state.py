"""N = 2 biphoton (SPDC-like) spatial state: double-Gaussian model.

Per transverse axis (x shown; y identical and independent):
  psi(x_s, x_i) ∝ exp[-(x_s + x_i)^2 / (16 s_p^2)] exp[-(x_s - x_i)^2 / (4 s_c^2)]
so that |psi|^2 gives  std((x_s + x_i)/2) = s_p  (pump / centroid width)
                       std(x_s - x_i)      = s_c  (pair correlation width).
2D state: Psi(r_s, r_i) = psi(x_s, x_i) psi(y_s, y_i)  (exactly factorised).

Reduced one-photon state (analytic, derived in docs/METHODS.md): Gaussian
Schell model  J(x1, x2) = sqrt(I0(x1) I0(x2)) mu(x1 - x2) with
  a = 1/(16 s_p^2), b = 1/(4 s_c^2)
  sigma_I^2 = (a + b) / (16 a b),   l^2 = (a + b) / (a - b)^2.
This is what lets us image the heralded marginal at full resolution without a
4-D tensor (a full 256^2 x 256^2 complex128 amplitude would need 64 GiB).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BiphotonParams:
    sigma_p_um: float = 30.0   # centroid (pump) width
    sigma_c_um: float = 1.0    # relative-position correlation width


def axis_grid(n, fov):
    dx = fov / n
    return (np.arange(n) - n / 2 + 0.5) * dx, dx


def psi_1d(n, fov, p: BiphotonParams, normalise=True):
    """Discretised 1D biphoton amplitude matrix psi[x_s, x_i] (sum |psi|^2 = 1)."""
    x, dx = axis_grid(n, fov)
    XS, XI = np.meshgrid(x, x, indexing="ij")
    psi = np.exp(-(XS + XI) ** 2 / (16 * p.sigma_p_um**2) - (XS - XI) ** 2 / (4 * p.sigma_c_um**2))
    psi = psi.astype(complex)
    if normalise:
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi


def gsm_parameters(p: BiphotonParams):
    a = 1 / (16 * p.sigma_p_um**2)
    b = 1 / (4 * p.sigma_c_um**2)
    sigma_I = np.sqrt((a + b) / (16 * a * b))
    ell = np.sqrt((a + b) / (a - b) ** 2)
    return sigma_I, ell


def reduced_state_numeric(psi):
    """rho_s = Tr_i |psi><psi|  (matrix J[x1, x2])."""
    return psi @ psi.conj().T


def reduced_state_gsm(n, fov, p: BiphotonParams):
    x, _ = axis_grid(n, fov)
    sI, ell = gsm_parameters(p)
    X1, X2 = np.meshgrid(x, x, indexing="ij")
    J = np.exp(-(X1**2 + X2**2) / (4 * sI**2)) * np.exp(-(X1 - X2) ** 2 / (2 * ell**2))
    return J / np.trace(J).real


def envelope_2d(n, fov, p: BiphotonParams):
    """One-photon intensity envelope I0(x, y) normalised to unit sum."""
    x, _ = axis_grid(n, fov)
    sI, _ = gsm_parameters(p)
    X, Y = np.meshgrid(x, x, indexing="xy")
    I0 = np.exp(-(X**2 + Y**2) / (2 * sI**2))
    return I0 / I0.sum()


def joint_position_probability_1d(psi):
    return np.abs(psi) ** 2
