"""Entanglement / separability diagnostics for the biphoton state.

* Pure-state criterion: entangled <=> Schmidt number K > 1 (purity of the
  reduced state < 1).
* EPR-type (Mancini-Giovannetti-Vitali-Tombesi 2002) product witness for
  continuous variables with [x, k] = i:
      separable  =>  Var(x_s - x_i) * Var(k_s + k_i) >= 1
  A value below 1 certifies entanglement (sufficient, not necessary).
  k is the transverse wavenumber in rad/um, x in um.
* Separable controls used in H4:
  - "correlated separable": classical mixture with the same near-field
    position correlations |psi|^2 but no two-photon coherence.
  - "product": Schmidt rank 1 (uncorrelated) pure state.
"""
from __future__ import annotations

import numpy as np

from quantum.schmidt_decomposition import schmidt, schmidt_number, entanglement_entropy


def epr_product(psi, dx):
    n = psi.shape[0]
    x = (np.arange(n) - n / 2) * dx
    XS, XI = np.meshgrid(x, x, indexing="ij")
    P = np.abs(psi) ** 2
    P /= P.sum()
    d = XS - XI
    var_x = np.sum(P * d**2) - np.sum(P * d) ** 2
    # momentum representation (centred, rad/um)
    phi = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(psi)))
    Pk = np.abs(phi) ** 2
    Pk /= Pk.sum()
    k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(n, d=dx))
    KS, KI = np.meshgrid(k, k, indexing="ij")
    s = KS + KI
    var_k = np.sum(Pk * s**2) - np.sum(Pk * s) ** 2
    return float(var_x), float(var_k), float(var_x * var_k)


def diagnostics(psi, dx):
    lam, _, _ = schmidt(psi)
    vx, vk, prod = epr_product(psi, dx)
    purity = float(np.sum(lam**2))
    return dict(schmidt_number=schmidt_number(lam), entropy_bits=entanglement_entropy(lam),
                purity_reduced=purity, var_x_minus=vx, var_k_plus=vk, epr_product=prod,
                epr_entangled=prod < 1.0, separable_pure=schmidt_number(lam) < 1 + 1e-6,
                normalisation=float(np.sum(np.abs(psi) ** 2)))


def product_state_like(psi):
    """Rank-1 product state with the same single-photon marginal intensities
    (uncorrelated control)."""
    P = np.abs(psi) ** 2
    ps = np.sqrt(P.sum(1))
    pi = np.sqrt(P.sum(0))
    out = np.outer(ps, pi).astype(complex)
    return out / np.sqrt(np.sum(np.abs(out) ** 2))


def qutip_entropy_check(psi):
    """Cross-check the Schmidt entropy with QuTiP's partial trace (small grids)."""
    import qutip as qt
    n = psi.shape[0]
    vec = qt.Qobj(psi.reshape(-1, 1), dims=[[n, n], [1, 1]])
    rho_s = vec.ptrace(0)
    return float(qt.entropy_vn(rho_s, base=2))
