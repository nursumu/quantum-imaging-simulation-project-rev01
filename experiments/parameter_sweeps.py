"""Core 180-condition sweep (Part IX) and secondary sweeps.

3 scenes x 3 doses x 5 efficiencies x 4 background ratios = 180 conditions,
fixed lambda = 810 nm, NA = 0.40, T_acq = 10 s, n_MC repetitions each.
Run from the command line (resumable):
    python -m experiments.parameter_sweeps --n-mc 100
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd

from config import ExperimentConfig, SWEEP_SCENES, SWEEP_DOSES, SWEEP_ETAS, SWEEP_BGS
from calculations import monte_carlo as mc
from experiments import experiment_manager as em


def core_conditions(scenes=SWEEP_SCENES, doses=SWEEP_DOSES, etas=SWEEP_ETAS, bgs=SWEEP_BGS):
    rows = [dict(cond=i, scene=s, dose=d, eta=e, bg=b)
            for i, (s, d, e, b) in enumerate(itertools.product(scenes, doses, etas, bgs))]
    return pd.DataFrame(rows)


def run(eid, progress=None, channels=None, stop_flag=None, max_new=None):
    cfg = em.load_config(eid)
    conds = em.load_table(eid, "conditions")
    channels = channels or em.load_meta(eid).get("channels")
    done = set(em.load_table(eid, "raw_reps").get("cond", pd.Series(dtype=int)).unique().tolist())
    em.update_meta(eid, status="running")
    t_start = time.time()
    caches = {}
    n_new = 0
    for scene in conds.scene.unique():
        todo = conds[(conds.scene == scene) & (~conds.cond.isin(done))]
        if todo.empty:
            continue
        caches = {scene: mc.build_scene_cache(scene, cfg)}
        for _, c in todo.iterrows():
            if (stop_flag is not None and stop_flag()) or (max_new is not None and n_new >= max_new):
                em.update_meta(eid, status="paused")
                return "paused"
            ccfg = cfg.with_(scene=scene, dose=float(c.dose), noise_eta=float(c.eta),
                             noise_bg_ratio=float(c.bg))
            raw, accts = mc.run_condition(caches[scene], ccfg, int(c.cond), channels=channels)
            em.append_rows(eid, "raw_reps", raw)
            acc_rows = []
            for ch, a in accts.items():
                d = a.to_dict()
                d["notes"] = "; ".join(d["notes"])
                acc_rows.append(dict(cond=int(c.cond), channel_key=ch, **d))
            em.append_rows(eid, "accounting", pd.DataFrame(acc_rows))
            done.add(int(c.cond))
            n_new += 1
            if progress:
                progress(len(done), len(conds), time.time() - t_start)
    finalise(eid)
    return "completed"


def finalise(eid):
    raw = em.load_table(eid, "raw_reps")
    conds = em.load_table(eid, "conditions")
    conds = conds[conds.cond.isin(raw.cond.unique())]
    s = mc.summarise(raw, conds)
    s.to_csv(em.path(eid) / "summary.csv", index=False)
    mc.channel_table(raw, conds).to_csv(em.path(eid) / "channels.csv", index=False)
    complete = len(conds) == em.load_meta(eid)["n_conditions"]
    em.update_meta(eid, status="completed" if complete else "partial",
                   finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=100)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--name", type=str, default="Core 180-condition sweep")
    a = ap.parse_args()
    if a.resume:
        eid = a.resume
    else:
        cfg = ExperimentConfig(n_mc=a.n_mc, seed=a.seed)
        eid = em.create(a.name, cfg, core_conditions())
    print("experiment", eid, flush=True)

    def prog(k, n, el):
        print(f"{k}/{n} conditions, {el:.0f}s elapsed", flush=True)
    print(run(eid, prog))


if __name__ == "__main__":
    main()
