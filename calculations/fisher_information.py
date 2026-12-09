"""Fisher information from the FULL outcome model (successful and failed outcomes).

F_theta = sum_k p_k (d ln p_k / d theta)^2 = sum_k (d p_k)^2 / p_k
For Poisson-distributed counts with means mu_k(theta): F = sum_k (d mu_k)^2 / mu_k.
Outcomes independent of theta (loss, zero-photon, one-photon for NOON N=2) are
included in the probability model and contribute exactly zero.
Cramér–Rao bound: Var(theta_hat) >= 1 / F (unbiased estimators only).
"""
from __future__ import annotations

import numpy as np


def fisher_from_probs(prob_fn, theta, h=1e-5):
    """Numerical Fisher information of a categorical model p(theta) (per trial)."""
    p = np.asarray(prob_fn(theta), float)
    dp = (np.asarray(prob_fn(theta + h)) - np.asarray(prob_fn(theta - h))) / (2 * h)
    ok = p > 1e-300
    return float(np.sum(dp[ok] ** 2 / p[ok]))


def fisher_poisson(mu_fn, theta, h=1e-5):
    mu = np.asarray(mu_fn(theta), float)
    dmu = (np.asarray(mu_fn(theta + h)) - np.asarray(mu_fn(theta - h))) / (2 * h)
    ok = mu > 1e-300
    return float(np.sum(dmu[ok] ** 2 / mu[ok]))


# ---- phase (per incident photon on the sample) ---------------------------------
def classical_dic_probs(dphi, theta, V, eta, T=1.0):
    """Per photon: (+ detected, - detected, lost)."""
    c = V * np.cos(dphi + theta)
    q = eta * T
    return np.array([q * (1 + c) / 2, q * (1 - c) / 2, 1 - q])


def noon2_probs(dphi, theta, V, eta, T=1.0):
    """Per pair: (two-photon +, two-photon -, one photon, zero photons)."""
    q = eta * T
    c = V * np.cos(2 * dphi + theta)
    return np.array([q * q * (1 + c) / 2, q * q * (1 - c) / 2, 2 * q * (1 - q), (1 - q) ** 2])


def fisher_classical_dic_per_photon(dphi, thetas, V, eta, T=1.0):
    th = np.atleast_1d(thetas)
    return float(np.mean([fisher_from_probs(lambda x: classical_dic_probs(x, t, V, eta, T), dphi)
                          for t in th]))


def fisher_noon2_per_photon(dphi, thetas, V, eta, T=1.0):
    th = np.atleast_1d(thetas)
    per_pair = np.mean([fisher_from_probs(lambda x: noon2_probs(x, t, V, eta, T), dphi) for t in th])
    return float(per_pair / 2)  # 2 photons per pair


def analytic_classical_dic(dphi, theta, V, eta, T=1.0):
    s, c = np.sin(dphi + theta), np.cos(dphi + theta)
    return eta * T * V**2 * s**2 / (1 - V**2 * c**2)


def analytic_noon2_per_pair(dphi, theta, V, eta, T=1.0):
    s, c = np.sin(2 * dphi + theta), np.cos(2 * dphi + theta)
    return (eta * T) ** 2 * 4 * V**2 * s**2 / (1 - V**2 * c**2)


# ---- absorption (per incident photon) ------------------------------------------
def fisher_absorption_classical(A, eta):
    """Single photon, outcome detected with prob eta (1-A). F_A = eta / (1 - A) per photon."""
    return eta / (1 - A)


def fisher_absorption_n2(A, eta):
    """Both photons through the same (strongly correlated) point: P(coinc) = eta^2 (1-A)^2.
    Per pair F_A = 4 eta^2 (1-A)^2 / (1 - eta^2 (1-A)^2) ... using the binary outcome model;
    the Poisson (low-probability) limit gives 4 eta^2. Returned per photon (pair / 2)."""
    p = eta**2 * (1 - A) ** 2
    dp = -2 * eta**2 * (1 - A)
    return float(dp**2 / (p * (1 - p)) / 2)


def fisher_absorption_heralded(A, eta_s, eta_i):
    p = eta_s * eta_i * (1 - A)
    dp = -eta_s * eta_i
    return float(dp**2 / (p * (1 - p)))


def crb(F_total):
    return np.inf if F_total <= 0 else 1.0 / np.sqrt(F_total)
