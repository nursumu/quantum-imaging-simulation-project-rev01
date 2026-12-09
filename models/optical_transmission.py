"""Complex transmission conventions (single implementation used everywhere).

t(r) = sqrt(T(r)) exp(i phi(r))       T: power transmittance, phi: phase delay
phi  = 2 pi dn d / lambda               dn: index difference, d: thickness
A    = 1 - T  for a purely absorptive sample; with scattering S: T = 1 - A - S
"""
from __future__ import annotations

import numpy as np


def phase_delay(dn, d_um, wavelength_um):
    return 2 * np.pi * np.asarray(dn) * np.asarray(d_um) / wavelength_um


def complex_transmission(T, phi):
    T = np.asarray(T, dtype=float)
    if np.any(T < 0) or np.any(T > 1):
        raise ValueError("power transmittance must lie in [0, 1]")
    return np.sqrt(T) * np.exp(1j * np.asarray(phi))


def transmittance_from_t(t):
    return np.abs(t) ** 2


def absorption_probability(T, S=0.0):
    return 1.0 - np.asarray(T) - np.asarray(S)


def wavenumber(wavelength_um):
    return 2 * np.pi / wavelength_um


def frequency_hz(wavelength_um):
    from config import C_LIGHT
    return C_LIGHT / (wavelength_um * 1e-6)


def photon_energy_j(wavelength_um):
    from config import H_PLANCK, C_LIGHT
    return H_PLANCK * C_LIGHT / (wavelength_um * 1e-6)
