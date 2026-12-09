"""Task-based image metrics."""
from __future__ import annotations

import numpy as np


def rmse(est, truth, mask=None):
    e = np.asarray(est, float) - np.asarray(truth, float)
    if mask is not None:
        e = e[mask]
    return float(np.sqrt(np.mean(e**2)))


def bias(est, truth, mask=None):
    e = np.asarray(est, float) - np.asarray(truth, float)
    if mask is not None:
        e = e[mask]
    return float(np.mean(e))


def cnr(img, roi_struct, roi_bg):
    a, b = img[roi_struct], img[roi_bg]
    den = np.sqrt(a.var(ddof=1) + b.var(ddof=1))
    return float(abs(a.mean() - b.mean()) / den) if den > 0 else float("inf")


def ssim(est, ref, data_range=None):
    """Secondary visual metric only (never mixed with phase errors)."""
    from skimage.metrics import structural_similarity
    est = np.asarray(est, float)
    ref = np.asarray(ref, float)
    dr = data_range if data_range is not None else float(ref.max() - ref.min() or 1.0)
    return float(structural_similarity(est, ref, data_range=dr))


def edge_width_10_90(profile, dx):
    """10-90 % rise distance of a monotone-ish edge profile (resolution proxy)."""
    p = np.asarray(profile, float)
    p = (p - p.min()) / (p.max() - p.min() + 1e-15)
    i10 = np.argmax(p >= 0.1)
    i90 = np.argmax(p >= 0.9)
    return abs(i90 - i10) * dx
