"""Detector and noise model (shared by all channels).

Separation of mechanisms (no double counting):
  * background  = external stray photons reaching the detector. Specified as a
    ratio to the mean *detected signal* counts per pixel (B/S). It is a photon
    flux, therefore it is subject to coincidence filtering in two-photon channels.
  * dark counts = detector-intrinsic false clicks, rate per pixel / channel.
  * readout noise = Gaussian electrons RMS per pixel per frame; applied ONLY to
    the 'camera' detector type, never to ideal photon counters ('spad').
Both background and dark counts are assumed calibrated (known means) and their
mean is subtracted by the estimators; their Poisson fluctuations remain.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from config import NoiseConfig


@dataclass
class NoiseLevels:
    bg_per_px: float      # mean background counts / pixel / acquisition (all frames)
    dark_per_px: float    # mean dark counts / pixel / acquisition
    readout_e: float      # per frame
    n_frames: int

    @property
    def mean_extra(self) -> float:
        return self.bg_per_px + self.dark_per_px


def noise_levels(noise: NoiseConfig, mean_signal_per_px: float, acq_time: float,
                 n_frames: int = 1) -> NoiseLevels:
    bg = noise.bg_ratio * mean_signal_per_px if noise.enable_background else 0.0
    dark = noise.dark_rate * acq_time if noise.enable_dark else 0.0
    ro = noise.readout_e if (noise.enable_readout and noise.detector == "camera") else 0.0
    return NoiseLevels(bg, dark, ro, n_frames)


def detect(mu_signal: np.ndarray, lv: NoiseLevels, rng: np.random.Generator) -> np.ndarray:
    """One acquisition (possibly summed over lv.n_frames frames).
    mu_signal already includes detection efficiency."""
    counts = rng.poisson(np.clip(mu_signal, 0, None) + lv.mean_extra).astype(float)
    if lv.readout_e > 0:
        counts += rng.normal(0.0, lv.readout_e * np.sqrt(lv.n_frames), size=counts.shape)
    return counts


def saturation_check(counts_per_px_per_s: float, max_rate: float) -> bool:
    return counts_per_px_per_s <= max_rate
