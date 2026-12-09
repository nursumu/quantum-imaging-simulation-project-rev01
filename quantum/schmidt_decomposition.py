"""Schmidt decomposition of a discretised bipartite pure state via SVD.

psi[x_s, x_i] = sum_k sqrt(lambda_k) u_k(x_s) v_k(x_i),  sum lambda_k = 1.
Schmidt number K = 1 / sum lambda_k^2 (K = 1 <=> product state).
For the factorised 2D state, lambda^(2D)_{kl} = lambda^x_k lambda^y_l and
K_2D = K_x K_y.
"""
from __future__ import annotations

import numpy as np


def schmidt(psi, k_max=None):
    U, s, Vh = np.linalg.svd(psi, full_matrices=False)
    lam = s**2
    lam = lam / lam.sum()
    if k_max is not None:
        U, lam, Vh = U[:, :k_max], lam[:k_max], Vh[:k_max]
    return lam, U, Vh.T


def schmidt_number(lam):
    lam = np.asarray(lam)
    return float(1.0 / np.sum(lam**2))


def entanglement_entropy(lam):
    lam = np.asarray(lam)
    lam = lam[lam > 1e-300]
    return float(-np.sum(lam * np.log2(lam)))


def modes_for_fraction(lam, frac=0.99):
    return int(np.searchsorted(np.cumsum(lam), frac) + 1)


def analytic_schmidt_number(sigma_p, sigma_c, dims=1):
    """Continuous double-Gaussian psi = exp(-a(x_s+x_i)^2 - b(x_s-x_i)^2):
    Schmidt coefficients are geometric, lambda_n = (1 - mu) mu^n,
    mu = ((sqrt b - sqrt a)/(sqrt b + sqrt a))^2, hence per axis
        K_1D = (1 + mu)/(1 - mu) = (r + 1/r)/2,  r = sqrt(b/a) = 2 s_p / s_c,
    and for the factorised 2D state K_2D = K_1D^2 (= the familiar
    (1/4)(r + 1/r)^2 form)."""
    r = 2 * sigma_p / sigma_c
    return (0.5 * (r + 1 / r)) ** dims
