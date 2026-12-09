"""Photon statistics primitives."""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def poisson_pmf(k, mu):
    k = np.asarray(k, dtype=float)
    mu = np.asarray(mu, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = k * np.log(mu) - mu - gammaln(k + 1)
    out = np.exp(logp)
    return np.where((mu == 0) & (k == 0), 1.0, np.where(mu == 0, 0.0, out))


def poisson_counts(mu, rng):
    return rng.poisson(np.clip(mu, 0, None))


def binomial_thinning(n, eta, rng):
    """Detection with efficiency eta of n photons (exact; Poisson stays Poisson)."""
    return rng.binomial(n, eta)


def pair_detection_probs(eta_s, eta_i, Ts=1.0, Ti=1.0):
    """Outcome probabilities for one photon pair with independent arm losses.
    Ts, Ti: sample transmission seen by each photon (1 if it does not hit the sample)."""
    ps, pi = eta_s * Ts, eta_i * Ti
    return dict(both=ps * pi, signal_only=ps * (1 - pi), idler_only=(1 - ps) * pi,
                none=(1 - ps) * (1 - pi))


def g2_from_counts(a, b):
    """Normalised second-order cross-correlation <ab>/(<a><b>) over frames (axis 0)."""
    return np.mean(a * b, axis=0) / (np.mean(a, axis=0) * np.mean(b, axis=0))
