"""Two-dimensional synthetic cell phantom (mathematical optical phantom).

NOT a biological specimen and NOT measured HeLa properties: every value is a
synthetic test condition inside the ranges of the specification.

Geometry (all in um, cell centred in the 51.2 x 51.2 um FOV):
  membrane ring, cytoplasm, nucleus, organelle-like disks, and a pair of
  weakly absorbing test disks with known centre-to-centre separation.

Optical maps produced on the simulation grid:
  A(r)  absorption probability            (0 .. 0.20)
  S(r)  scattering / other loss probability (default 0)
  T(r)  power transmittance = 1 - A - S
  dn(r) refractive-index difference to the medium
  d(r)  thickness (um)
  phi(r) = 2 pi dn d / lambda  (rad, clipped to 0 .. 1.5 by scaling)
  t(r) = sqrt(T) exp(i phi)

Edges are smoothed with a tanh profile of width `edge_um` so that the maps are
approximately band-limited; this is what makes the 256 -> 512 grid
convergence test meaningful.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np

SCENES = ("absorption", "phase", "mixed")


@dataclass
class PhantomParams:
    scene: str = "mixed"
    cell_diam_um: float = 24.0
    cell_aspect: float = 0.85          # minor/major axis ratio
    nucleus_diam_um: float = 8.0
    nucleus_offset_um: tuple = (-3.0, 1.5)
    membrane_width_um: float = 0.8
    cell_height_um: float = 4.0        # max thickness of the cytoplasm dome
    nucleus_height_um: float = 1.5     # extra thickness of the nucleus
    organelles: tuple = ((5.0, -4.0, 1.6), (6.5, 3.0, 1.2), (-6.0, -6.0, 1.4))  # (x, y, diameter)
    test_disk_diam_um: float = 2.0
    test_separation_um: float = 2.6    # centre-to-centre, 0.25 .. 3 (gap = sep - diam)
    test_centre_um: tuple = (3.0, 7.0)
    edge_um: float = 0.15               # tanh edge width (um), << optical resolution (~1 um)
    # optical properties (scene presets override below)
    a_membrane: float = 0.0
    a_cyto: float = 0.0
    a_nucleus: float = 0.0
    a_organelle: float = 0.0
    a_test: float = 0.0
    dn_cyto: float = 0.0
    dn_nucleus: float = 0.0
    dn_organelle: float = 0.0
    scatter: float = 0.0               # uniform extra loss inside the cell (not absorption)
    max_phase_rad: float = 1.5
    max_abs: float = 0.20

    def to_dict(self):
        return asdict(self)


def preset(scene: str, **overrides) -> PhantomParams:
    if scene not in SCENES:
        raise ValueError(f"unknown scene {scene}")
    p = PhantomParams(scene=scene)
    absorb = dict(a_membrane=0.06, a_cyto=0.02, a_nucleus=0.08, a_organelle=0.12, a_test=0.15)
    weak_abs = dict(a_membrane=0.004, a_cyto=0.001, a_nucleus=0.003, a_organelle=0.004, a_test=0.005)
    phase = dict(dn_cyto=0.018, dn_nucleus=0.030, dn_organelle=0.040)
    weak_phase = dict(dn_cyto=0.0008, dn_nucleus=0.0012, dn_organelle=0.0015)
    if scene == "absorption":
        kw = {**absorb, **weak_phase}
    elif scene == "phase":
        kw = {**weak_abs, **phase}
    else:
        kw = {**absorb, **phase}
    kw.update(overrides)
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def _soft(mask_dist: np.ndarray, edge: float) -> np.ndarray:
    """Smooth indicator from signed distance (positive inside)."""
    return 0.5 * (1.0 + np.tanh(mask_dist / max(edge, 1e-9)))


def coords(n: int, fov: float):
    dx = fov / n
    # cell-centred sampling: grid points sit at the centres of n x n sub-cells,
    # so detector-pixel geometry is identical for every grid refinement
    x = (np.arange(n) - n / 2 + 0.5) * dx
    X, Y = np.meshgrid(x, x, indexing="xy")
    return X, Y


def generate(params: PhantomParams, n: int = 256, fov_um: float = 51.2,
             wavelength_um: float = 0.810) -> dict:
    p = params
    X, Y = coords(n, fov_um)
    a = p.cell_diam_um / 2
    b = a * p.cell_aspect
    rho = np.sqrt((X / a) ** 2 + (Y / b) ** 2)          # 1 at the boundary
    dist_cell = (1 - rho) * b                            # approx signed distance (um)
    cell = _soft(dist_cell, p.edge_um)
    membrane = _soft(dist_cell, p.edge_um) - _soft(dist_cell - p.membrane_width_um, p.edge_um)

    nx, ny = p.nucleus_offset_um
    rn = p.nucleus_diam_um / 2
    rN = np.hypot(X - nx, Y - ny)
    nucleus = _soft(rn - rN, p.edge_um)

    organ = np.zeros_like(X)
    for (ox, oy, od) in p.organelles:
        organ = np.maximum(organ, _soft(od / 2 - np.hypot(X - ox, Y - oy), p.edge_um))

    tx, ty = p.test_centre_um
    h = p.test_separation_um / 2
    r_t = p.test_disk_diam_um / 2
    disk1 = _soft(r_t - np.hypot(X - (tx - h), Y - ty), p.edge_um)
    disk2 = _soft(r_t - np.hypot(X - (tx + h), Y - ty), p.edge_um)
    tests = np.clip(disk1 + disk2, 0, 1)

    cyto = np.clip(cell - membrane - nucleus - organ - tests, 0, 1)

    # thickness: dome for the cytoplasm, extra dome over the nucleus
    dome = p.cell_height_um * np.sqrt(np.clip(1 - rho**2, 0, 1)) * cell
    nuc_dome = p.nucleus_height_um * np.sqrt(np.clip(1 - (rN / rn) ** 2, 0, 1)) * nucleus
    d = dome + nuc_dome

    A = (p.a_membrane * membrane + p.a_cyto * cyto + p.a_nucleus * nucleus
         + p.a_organelle * organ + p.a_test * tests)
    A = np.clip(A, 0, p.max_abs)
    S = p.scatter * cell
    T = np.clip(1.0 - A - S, 0.0, 1.0)

    dn = (p.dn_cyto * np.clip(cell - nucleus - organ, 0, 1) + p.dn_nucleus * nucleus
          + p.dn_organelle * organ)
    phi = 2 * np.pi * dn * d / wavelength_um
    phase_scale = 1.0
    if phi.max() > p.max_phase_rad:
        phase_scale = p.max_phase_rad / phi.max()
        phi = phi * phase_scale
        dn = dn * phase_scale  # keep phi = 2 pi dn d / lambda exact

    t = np.sqrt(T) * np.exp(1j * phi)
    return dict(
        X=X, Y=Y, dx=fov_um / n, n=n, fov=fov_um, wavelength=wavelength_um,
        cell=cell, membrane=membrane, nucleus=nucleus, organelles=organ,
        test_disks=tests, disk1=disk1, disk2=disk2, cyto=cyto,
        A=A, S=S, T=T, dn=dn, d=d, phi=phi, t=t, phase_scale=phase_scale,
        params=p,
    )


def roi_masks(ph: dict, det_bin: int) -> dict:
    """Detector-level ROIs (fraction of pixel covered >= 0.5)."""
    from calculations.optical_propagation import bin_pixels
    b2 = det_bin * det_bin
    cell = bin_pixels(ph["cell"], det_bin) / b2 > 0.5
    test = bin_pixels(ph["test_disks"], det_bin) / b2 > 0.4
    nuc = bin_pixels(ph["nucleus"], det_bin) / b2 > 0.5
    # background ring around the test pair, inside the cell, excluding structures
    from scipy.ndimage import binary_dilation
    ring = binary_dilation(test, iterations=3) & ~binary_dilation(test, iterations=1)
    busy = bin_pixels(ph["organelles"] + ph["nucleus"] + ph["membrane"], det_bin) / b2 > 0.2
    ring = ring & cell & ~busy
    return dict(cell=cell, test=test, nucleus=nuc, test_bg=ring)
