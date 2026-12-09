"""Optics, phantom and pixel-integration validation."""
import numpy as np
import pytest

from calculations.optical_propagation import (asm_propagate, pupil, coherent_image, bin_pixels,
                                              fourier_shift, fourier_downsample)
from models import cell_phantom as cp
from models.optical_transmission import complex_transmission, phase_delay

N, FOV, LAM = 128, 25.6, 0.81
DX = FOV / N


def bandlimited_field(seed=0, fmax=0.4):
    rng = np.random.default_rng(seed)
    U = np.fft.fft2(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    return np.fft.ifft2(U * pupil(N, DX, LAM, fmax * LAM))


def test_asm_plane_wave_invariant():
    u = np.ones((N, N), complex)
    out = asm_propagate(u, DX, LAM, 10.0)
    assert np.allclose(np.abs(out), 1.0, atol=1e-12)


def test_asm_energy_conservation_propagating():
    u = bandlimited_field()
    out = asm_propagate(u, DX, LAM, 25.0)
    rel = abs(np.sum(np.abs(out) ** 2) / np.sum(np.abs(u) ** 2) - 1)
    assert rel < 1e-10


def test_asm_forward_backward():
    u = bandlimited_field(1)
    # evanescent components cannot be back-propagated (exponential growth of
    # round-off), so the round trip is tested on the propagating band
    back = asm_propagate(asm_propagate(u, DX, LAM, 15.0, True), DX, LAM, -15.0, True)
    assert np.max(np.abs(back - u)) / np.max(np.abs(u)) < 1e-10


def test_asm_evanescent_decay():
    # a grating with spatial frequency above 1/lambda must decay, not propagate
    x = np.arange(N) * DX
    f = 1.5 / LAM
    f = round(f * FOV) / FOV
    u = np.tile(np.cos(2 * np.pi * f * x), (N, 1)).astype(complex)
    out = asm_propagate(u, DX, LAM, 2.0)
    assert np.max(np.abs(out)) < 1e-3


def test_pupil_cutoff():
    x = np.arange(N) * DX
    lo = round(0.3 * FOV) / FOV   # below NA/lambda = 0.494
    hi = round(0.7 * FOV) / FOV   # above
    for f, keep in ((lo, True), (hi, False)):
        u = np.tile(np.exp(2j * np.pi * f * x), (N, 1))
        out = coherent_image(u, DX, LAM, 0.4)
        assert (np.max(np.abs(out)) > 0.99) == keep


def test_pixel_integration_conserves_total():
    a = np.random.default_rng(2).random((N, N))
    assert np.isclose(bin_pixels(a, 4).sum(), a.sum(), rtol=1e-12)


def test_fourier_shift_integer_equals_roll():
    a = np.random.default_rng(3).random((N, N))
    s = fourier_shift(a, 3 * DX, 0.0, DX)
    assert np.allclose(s, np.roll(a, 3, axis=1), atol=1e-10)


def test_fourier_downsample_bandlimited_exact():
    u = bandlimited_field(4, fmax=0.3)
    d = fourier_downsample(u, 64)
    assert np.allclose(d, u[::2, ::2], atol=1e-10)


@pytest.mark.parametrize("scene", cp.SCENES)
def test_phantom_ranges_and_conventions(scene):
    ph = cp.generate(cp.preset(scene), n=256)
    assert ph["A"].min() >= 0 and ph["A"].max() <= 0.20 + 1e-12
    assert ph["phi"].min() >= -1e-12 and ph["phi"].max() <= 1.5 + 1e-9
    assert np.allclose(ph["T"], 1 - ph["A"] - ph["S"])
    assert np.allclose(ph["t"], complex_transmission(ph["T"], ph["phi"]))
    assert np.allclose(ph["phi"], phase_delay(ph["dn"], ph["d"], 0.81))
    # purely absorptive limit: A = 1 - T
    assert np.allclose(ph["A"], 1 - ph["T"]) or ph["S"].max() > 0


def test_phantom_zero_absorption_unit_transmittance():
    p = cp.preset("phase", a_membrane=0, a_cyto=0, a_nucleus=0, a_organelle=0, a_test=0)
    ph = cp.generate(p, n=128)
    assert np.allclose(ph["T"], 1.0)


def test_phantom_zero_phase_no_phase_contrast():
    p = cp.preset("absorption", dn_cyto=0, dn_nucleus=0, dn_organelle=0)
    ph = cp.generate(p, n=128)
    assert np.allclose(ph["phi"], 0.0)


def test_test_disk_separation():
    p = cp.preset("mixed", test_separation_um=2.6)
    ph = cp.generate(p, n=512)
    X = ph["X"]
    c1 = (X * ph["disk1"]).sum() / ph["disk1"].sum()
    c2 = (X * ph["disk2"]).sum() / ph["disk2"].sum()
    assert abs((c2 - c1) - 2.6) < 0.01
