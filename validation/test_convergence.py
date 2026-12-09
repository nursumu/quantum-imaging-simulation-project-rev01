"""Grid-convergence tests: 256 x 256 vs 512 x 512 (same FOV, same detector pixels).

Designated noise-free primary metrics must change by <= 2 %:
  * Ch1 test-feature absorption estimate
  * Ch3 heralded test-feature absorption estimate
  * Ch3 'both' test-feature absorption estimate
  * DIC: RMS of the ideal image-plane phase difference over the cell (Ch4)
  * N=2: RMS of the ideal two-photon phase-difference over the cell (Ch5)
"""
import numpy as np
import pytest

from config import ExperimentConfig
from models import cell_phantom as cp, coherent_imaging as ch1, classical_dic as ch4
from quantum.joint_probability import gsm_marginal, both_marginal
from quantum.biphoton_state import BiphotonParams
from calculations.optical_propagation import bin_pixels


def metrics(n):
    cfg = ExperimentConfig().with_(optics_grid_n=n, optics_det_bin=n // 64)
    ph = cp.generate(cp.preset("mixed"), n=n)
    roi = cp.roi_masks(ph, cfg.optics.det_bin)
    b = cfg.optics.det_bin
    p1 = ch1.prepare(ph, cfg)
    A = lambda T: 1 - T[roi["test"]].mean()
    p = BiphotonParams(cfg.biphoton_pump_um, cfg.biphoton_sigma_um)
    Mh, _ = gsm_marginal(ph["t"], 51.2, 0.81, 0.4, p)
    M0, _ = gsm_marginal(np.ones_like(ph["t"]), 51.2, 0.81, 0.4, p)
    Cb, _ = both_marginal(ph["t"], 51.2, 0.81, 0.4, p)
    f = ch4.dic_fields(ph, cfg)
    cell = roi["cell"]
    return dict(
        ch1_A=A(p1["I_rel"]),
        ch3h_A=A(bin_pixels(Mh, b) / bin_pixels(M0, b)),
        ch3b_A=A(np.sqrt(bin_pixels(Cb, b) / bin_pixels(M0, b))),
        dic_rms=np.sqrt(np.mean(np.angle(f["X1"])[cell] ** 2)),
        noon_rms=np.sqrt(np.mean((np.angle(f["X2"]) / 2)[cell] ** 2)),
    )


@pytest.fixture(scope="module")
def both_grids():
    return metrics(256), metrics(512)


@pytest.mark.slow
@pytest.mark.parametrize("key", ["ch1_A", "ch3h_A", "ch3b_A", "dic_rms", "noon_rms"])
def test_grid_refinement_within_2_percent(both_grids, key):
    m256, m512 = both_grids
    rel = abs(m256[key] - m512[key]) / abs(m512[key])
    assert rel <= 0.02, f"{key}: 256 -> {m256[key]:.5f}, 512 -> {m512[key]:.5f}, change {rel:.2%}"
