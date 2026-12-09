"""Noise-source registry and per-pixel variance budget.

Each source can be switched on/off independently through NoiseConfig
(enable_background / enable_dark / enable_readout). Applicability:
  shot noise        all detectors (Poisson)
  background        all detectors; rejected by coincidence counting except accidentals
  dark counts       all detectors (independent of background - no double counting)
  readout noise     cameras only (never photon counters)
  accidentals       coincidence channels (Ch3, Ch5)
  timing jitter     coincidence channels (window efficiency)
  phase drift       interferometric channels (Ch4, Ch5)
"""
from __future__ import annotations

from config import NoiseConfig

SOURCES = {
    "shot": ("all", "Poisson variance = mean"),
    "background": ("all", "B/S x mean blank signal per pixel"),
    "dark": ("all", "rate x time per pixel/channel"),
    "readout": ("camera", "Gaussian, e- RMS per pixel per frame"),
    "accidental": ("coincidence", "R_s R_i dt"),
    "jitter": ("coincidence", "window efficiency erf(dt/4 sigma_j)"),
    "drift": ("interferometric", "theta + N(0, sigma_drift) per setting"),
}


def variance_budget(mean_signal: float, noise: NoiseConfig, acq_time: float, n_frames: int = 1) -> dict:
    """Per-pixel variance contributions (counts^2) for a single-photon-counting channel."""
    bg = noise.bg_ratio * mean_signal if noise.enable_background else 0.0
    dark = noise.dark_rate * acq_time if noise.enable_dark else 0.0
    ro = (noise.readout_e**2 * n_frames) if (noise.enable_readout and noise.detector == "camera") else 0.0
    return {"signal shot noise": mean_signal, "background": bg, "dark counts": dark, "readout": ro,
            "total": mean_signal + bg + dark + ro}
