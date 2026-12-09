"""Experiment records on disk (results/experiments/<id>/).

Files per experiment:
  meta.json          id, name, created, environment, status, validation status
  config.json        full ExperimentConfig (incl. seed)
  conditions.csv     the condition grid
  raw_reps.csv       one row per (condition, repetition, channel)  - appended incrementally
  accounting.csv     photon/time accounting per (condition, channel) - appended
  summary.csv        comparisons with CIs, Holm, classification (rebuilt on demand)
  channels.csv       per-channel RMSE with CIs (rebuilt on demand)
Interrupted runs resume at the first condition missing from raw_reps.csv.
"""
from __future__ import annotations

import json
import uuid
import datetime as _dt
from pathlib import Path

import pandas as pd

from config import ExperimentConfig
from experiments.reproducibility import environment, ROOT

EXP_DIR = ROOT / "results" / "experiments"


def new_id(prefix="EXP"):
    return f"{prefix}-{_dt.datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def create(name: str, cfg: ExperimentConfig, conditions: pd.DataFrame, kind="sweep", channels=None) -> str:
    eid = new_id()
    d = EXP_DIR / eid
    d.mkdir(parents=True, exist_ok=True)
    meta = dict(id=eid, name=name, kind=kind, created=_dt.datetime.now().isoformat(timespec="seconds"),
                environment=environment(), status="created", n_conditions=int(len(conditions)),
                validation=validation_status(), channels=channels)
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    (d / "config.json").write_text(cfg.to_json())
    conditions.to_csv(d / "conditions.csv", index=False)
    return eid


def path(eid) -> Path:
    return EXP_DIR / eid


def load_meta(eid) -> dict:
    return json.loads((path(eid) / "meta.json").read_text())


def update_meta(eid, **kw):
    m = load_meta(eid)
    m.update(kw)
    (path(eid) / "meta.json").write_text(json.dumps(m, indent=2, default=str))


def load_config(eid) -> ExperimentConfig:
    return ExperimentConfig.from_dict(json.loads((path(eid) / "config.json").read_text()))


def load_table(eid, name) -> pd.DataFrame:
    f = path(eid) / f"{name}.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def append_rows(eid, name, df: pd.DataFrame):
    f = path(eid) / f"{name}.csv"
    df.to_csv(f, mode="a", header=not f.exists(), index=False)


def list_experiments() -> list[dict]:
    if not EXP_DIR.exists():
        return []
    out = []
    for d in sorted(EXP_DIR.iterdir(), reverse=True):
        if (d / "meta.json").exists():
            try:
                out.append(json.loads((d / "meta.json").read_text()))
            except Exception:
                pass
    return out


def validation_status() -> dict:
    f = ROOT / "results" / "reports" / "validation_report.json"
    if f.exists():
        r = json.loads(f.read_text())
        return dict(passed=r.get("passed"), failed=r.get("failed"), when=r.get("when"))
    return dict(passed=None, failed=None, when=None, note="validation suite not yet run")
