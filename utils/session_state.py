"""Shared experimental configuration across pages (Streamlit session state)
and cached heavy computations keyed by the shared configuration."""
from __future__ import annotations

import json

import numpy as np
import streamlit as st

from config import ExperimentConfig
from models import cell_phantom as cp


def get_cfg() -> ExperimentConfig:
    if "cfg" not in st.session_state:
        st.session_state.cfg = ExperimentConfig()
    return st.session_state.cfg


def set_cfg(cfg: ExperimentConfig):
    st.session_state.cfg = cfg


def get_phantom_overrides() -> dict:
    return st.session_state.setdefault("phantom_overrides", {})


def phantom_key():
    cfg = get_cfg()
    return json.dumps(dict(scene=cfg.scene, ov=get_phantom_overrides(), n=cfg.optics.grid_n,
                           lam=cfg.optics.wavelength_um), sort_keys=True, default=str)


@st.cache_resource(max_entries=6, show_spinner="Generating synthetic phantom…")
def _phantom(key: str):
    d = json.loads(key)
    p = cp.preset(d["scene"], **d["ov"])
    ph = cp.generate(p, n=d["n"], wavelength_um=d["lam"])
    return ph


def phantom():
    """The shared phantom used by ALL channels."""
    return _phantom(phantom_key())


def roi():
    cfg = get_cfg()
    return cp.roi_masks(phantom(), cfg.optics.det_bin)


@st.cache_resource(max_entries=4, show_spinner="Computing biphoton propagation (GSM tilt sums)…")
def _qmc_prep(key: str, cfg_json: str, want_joint: bool):
    from models import biphoton_qmc as ch3
    cfg = ExperimentConfig.from_dict(json.loads(cfg_json))
    return ch3.prepare(_phantom(key), cfg, want_joint=want_joint)


def qmc_prep(want_joint=False):
    cfg = get_cfg()
    # only the dose/noise-independent part enters the cache key
    rel = ExperimentConfig(scene=cfg.scene, optics=cfg.optics, biphoton_sigma_um=cfg.biphoton_sigma_um,
                           biphoton_pump_um=cfg.biphoton_pump_um)
    return _qmc_prep(phantom_key(), rel.to_json(), want_joint)


@st.cache_resource(max_entries=4, show_spinner="Computing sheared DIC fields…")
def _dic_fields(key: str, shear: float, na: float, lam: float):
    from models import classical_dic as ch4
    cfg = ExperimentConfig().with_(shear_um=shear, optics_na=na, optics_wavelength_um=lam)
    return ch4.dic_fields(_phantom(key), cfg)


def dic_fields():
    cfg = get_cfg()
    return _dic_fields(phantom_key(), cfg.shear_um, cfg.optics.na, cfg.optics.wavelength_um)


def noise_sidebar(prefix="", show=("dose", "eta", "bg", "dark", "readout", "detector")):
    """Shared noise / dose controls; writes into the shared configuration."""
    cfg = get_cfg()
    nz = cfg.noise
    with st.sidebar:
        st.markdown("### Shared acquisition settings")
        kw = {}
        if "dose" in show:
            dose = st.select_slider("Sample photon dose (total incident)", [1e3, 1e4, 1e5, 1e6, 1e7, 1e8],
                                    value=cfg.dose if cfg.dose in [1e3, 1e4, 1e5, 1e6, 1e7, 1e8] else 1e5,
                                    format_func=lambda v: f"{v:.0e}", key=prefix + "dose")
            kw["dose"] = float(dose)
        if "eta" in show:
            kw["noise_eta"] = st.select_slider("Total arm efficiency η", [0.1, 0.3, 0.5, 0.7, 0.9],
                                               value=nz.eta if nz.eta in [0.1, 0.3, 0.5, 0.7, 0.9] else 0.7,
                                               key=prefix + "eta")
        if "bg" in show:
            kw["noise_bg_ratio"] = st.select_slider("Background / signal ratio", [0.0, 0.1, 1.0, 10.0],
                                                    value=nz.bg_ratio if nz.bg_ratio in [0.0, 0.1, 1.0, 10.0] else 0.1,
                                                    key=prefix + "bg")
            kw["noise_enable_background"] = st.checkbox("Background on", nz.enable_background, key=prefix + "bgon")
        if "dark" in show:
            kw["noise_dark_rate"] = float(st.select_slider("Dark counts (/s/channel)", [0.0, 10.0, 100.0],
                                                           value=nz.dark_rate if nz.dark_rate in [0.0, 10.0, 100.0] else 0.0,
                                                           key=prefix + "dark"))
            kw["noise_enable_dark"] = st.checkbox("Dark counts on", nz.enable_dark, key=prefix + "darkon")
        if "detector" in show:
            kw["noise_detector"] = st.radio("Detector type", ["spad", "camera"],
                                            index=0 if nz.detector == "spad" else 1, horizontal=True,
                                            key=prefix + "det",
                                            help="Readout noise applies only to cameras (never to photon counters).")
        if "readout" in show:
            kw["noise_readout_e"] = float(st.select_slider("Readout noise (e⁻ RMS/px/frame)", [0.0, 1.0, 3.0],
                                                           value=nz.readout_e if nz.readout_e in [0.0, 1.0, 3.0] else 0.0,
                                                           key=prefix + "ro"))
        st.caption(f"Acquisition time fixed at {cfg.acq_time_s:g} s · λ = {cfg.optics.wavelength_um * 1e3:.0f} nm · "
                   f"NA = {cfg.optics.na} · scene = **{cfg.scene}**")
    cfg = cfg.with_(**kw)
    set_cfg(cfg)
    return cfg


def seed_input(key="seed"):
    cfg = get_cfg()
    s = st.sidebar.number_input("Random seed", 0, 2**31 - 1, cfg.seed, key=key)
    set_cfg(cfg.with_(seed=int(s)))
    return np.random.default_rng(int(s))
