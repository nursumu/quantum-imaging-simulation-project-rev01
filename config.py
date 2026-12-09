"""Shared experimental configuration.

A single source of truth for every parameter that more than one channel uses.
Justification for adding this file to the prescribed layout: the specification
requires that all channels share the same phantom and the same dose / time
accounting; keeping those parameters in one dataclass prevents inconsistent
copies across pages and modules.

Units: lengths in micrometres (um), time in seconds, phase in radians.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
import json

CODE_VERSION = "0.1.0"

# Physical constants (SI)
H_PLANCK = 6.62607015e-34  # J s
C_LIGHT = 299792458.0      # m / s


@dataclass(frozen=True)
class OpticsConfig:
    wavelength_um: float = 0.810
    na: float = 0.40
    fov_um: float = 51.2
    grid_n: int = 256            # simulation grid (main); 512 for convergence
    det_bin: int = 4             # detector pixel = det_bin x det_bin grid points

    @property
    def dx_um(self) -> float:
        return self.fov_um / self.grid_n

    @property
    def det_n(self) -> int:
        return self.grid_n // self.det_bin

    @property
    def det_pixel_um(self) -> float:
        return self.dx_um * self.det_bin


@dataclass(frozen=True)
class NoiseConfig:
    eta: float = 0.7                 # total arm efficiency (optics x detector)
    bg_ratio: float = 0.1            # background / signal (detected counts, per pixel)
    dark_rate: float = 0.0           # dark counts / s / pixel(channel)
    readout_e: float = 0.0           # readout noise e- RMS / pixel / frame (cameras only)
    detector: str = "spad"           # "spad" (photon counter) or "camera"
    coinc_window_ns: float = 1.0     # full coincidence window width
    jitter_ns: float = 0.1           # timing jitter RMS per detector
    visibility_classical: float = 0.98
    visibility_quantum: float = 0.90
    phase_drift_rad: float = 0.0     # RMS phase drift per phase-offset setting
    enable_background: bool = True
    enable_dark: bool = True
    enable_readout: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    scene: str = "mixed"             # "absorption" | "phase" | "mixed"
    dose: float = 1e5                # total photons incident on the sample
    acq_time_s: float = 10.0
    n_mc: int = 100
    seed: int = 12345
    shear_um: float = 0.4
    phase_offsets: tuple = (0.0, 1.5707963267948966, 3.141592653589793, 4.71238898038469)
    corr_contrast: float = 1.0       # Ch2 common-modulation contrast c (0 = control)
    corr_frames: int = 50            # Ch2 frames
    biphoton_sigma_um: float = 1.0   # relative-coordinate correlation width
    biphoton_pump_um: float = 30.0   # pump (centre-of-mass) width
    qmc_mode: str = "heralded"       # "heralded" (signal through sample) | "both"
    max_pair_rate: float = 1e7       # source limit, pairs / s
    max_pixel_rate: float = 1e7      # detector saturation, counts / s / pixel
    optics: OpticsConfig = field(default_factory=OpticsConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["phase_offsets"] = list(self.phase_offsets)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @staticmethod
    def from_dict(d: dict) -> "ExperimentConfig":
        d = dict(d)
        optics = OpticsConfig(**d.pop("optics", {}))
        noise = NoiseConfig(**d.pop("noise", {}))
        if "phase_offsets" in d:
            d["phase_offsets"] = tuple(d["phase_offsets"])
        return ExperimentConfig(optics=optics, noise=noise, **d)

    def with_(self, **kw) -> "ExperimentConfig":
        optics_kw = {k[7:]: kw.pop(k) for k in list(kw) if k.startswith("optics_")}
        noise_kw = {k[6:]: kw.pop(k) for k in list(kw) if k.startswith("noise_")}
        cfg = replace(self, **kw)
        if optics_kw:
            cfg = replace(cfg, optics=replace(cfg.optics, **optics_kw))
        if noise_kw:
            cfg = replace(cfg, noise=replace(cfg.noise, **noise_kw))
        return cfg


# Core sweep definition (Part IX)
SWEEP_SCENES = ("absorption", "phase", "mixed")
SWEEP_DOSES = (1e4, 1e5, 1e6)
SWEEP_ETAS = (0.1, 0.3, 0.5, 0.7, 0.9)
SWEEP_BGS = (0.0, 0.1, 1.0, 10.0)
