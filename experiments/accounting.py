"""Photon and time accounting (Part VI). One record per channel and acquisition.

Expected values unless noted. Sample dose = photons that physically reach the
sample. Reference-arm photons and calibration photons are NOT sample dose; they
are reported separately as source consumption.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np

from models.optical_transmission import photon_energy_j


@dataclass
class Accounting:
    channel: str
    acq_time_s: float
    source_photons: float = 0.0          # all photons emitted by the source (pairs counted x2)
    source_pairs: float = 0.0
    sample_incident: float = 0.0
    sample_exposures: int = 1            # number of times each sample point is illuminated
    sample_absorbed: float = 0.0
    sample_scattered: float = 0.0
    transmitted: float = 0.0
    reference_photons: float = 0.0
    calibration_photons: float = 0.0     # off-sample calibration (assumed noise-free)
    lost_optics: float = 0.0             # outside NA / vignetting
    lost_detector: float = 0.0           # detection inefficiency
    detected_signal: float = 0.0
    detected_reference: float = 0.0
    true_coincidences: float = 0.0
    accidental_coincidences: float = 0.0
    background_counts: float = 0.0
    dark_counts: float = 0.0
    recorded_counts: float = 0.0         # realised (this Monte Carlo draw)
    rejected_events: float = 0.0         # post-selection losses (kept in the books)
    settings: int = 1
    wall_clock_s: float = 0.0
    feasible: bool = True
    notes: list = field(default_factory=list)

    def check_rate(self, rate, limit, what):
        if rate > limit:
            self.feasible = False
            self.notes.append(f"INFEASIBLE: {what} {rate:.3g}/s exceeds limit {limit:.3g}/s")

    def absorbed_energy_j(self, wavelength_um):
        return self.sample_absorbed * photon_energy_j(wavelength_um)

    def info_per_photon(self, fisher_total):
        """Fisher information per absorbed photon; per incident photon if N_abs = 0."""
        if self.sample_absorbed > 0:
            return fisher_total / self.sample_absorbed, "per absorbed photon"
        return fisher_total / max(self.sample_incident, 1e-300), "per incident photon"

    def table(self, wavelength_um=0.81):
        rows = [
            ("Total source photons", self.source_photons),
            ("Source pairs", self.source_pairs),
            ("Sample incident photons", self.sample_incident),
            ("Sample absorbed photons", self.sample_absorbed),
            ("Absorbed energy (J)", self.absorbed_energy_j(wavelength_um)),
            ("Scattered / other sample loss", self.sample_scattered),
            ("Transmitted photons", self.transmitted),
            ("Reference photons (not sample dose)", self.reference_photons),
            ("Calibration photons (off-sample)", self.calibration_photons),
            ("Lost in optics (outside NA)", self.lost_optics),
            ("Lost at detector (1-eta)", self.lost_detector),
            ("Detected signal photons", self.detected_signal),
            ("Detected reference photons", self.detected_reference),
            ("True coincidences", self.true_coincidences),
            ("Accidental coincidences", self.accidental_coincidences),
            ("Background counts", self.background_counts),
            ("Dark counts", self.dark_counts),
            ("Recorded counts (this draw)", self.recorded_counts),
            ("Rejected (post-selected away)", self.rejected_events),
            ("Measurement settings", self.settings),
            ("Simulated acquisition time (s)", self.acq_time_s),
            ("Computer wall-clock time (s)", self.wall_clock_s),
            ("Feasible", self.feasible),
        ]
        return rows

    def to_dict(self):
        return asdict(self)
