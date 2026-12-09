"""Run the validation suite and write results/reports/validation_report.json.

    python -m validation.run_all          (all tests, incl. slow ones)
The report is read by the Methodology & Validation page and recorded in every
experiment's metadata. A model is only labelled 'validated' if its tests pass.
"""
from __future__ import annotations

import datetime as _dt
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "reports" / "validation_report.json"


class Collector:
    def __init__(self):
        self.rows = []

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
            self.rows.append(dict(test=report.nodeid, outcome=report.outcome,
                                  duration=round(report.duration, 3),
                                  message=str(report.longrepr)[-600:] if report.failed else ""))


def main(extra_args=None):
    c = Collector()
    args = [str(ROOT / "validation"), "-q", "-p", "no:cacheprovider"] + (extra_args or [])
    code = pytest.main(args, plugins=[c])
    passed = sum(r["outcome"] == "passed" for r in c.rows)
    failed = sum(r["outcome"] == "failed" for r in c.rows)
    rep = dict(when=_dt.datetime.now().isoformat(timespec="seconds"), passed=passed,
               failed=failed, exit_code=int(code), tests=c.rows)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(rep, indent=2))
    print(f"validation: {passed} passed, {failed} failed -> {REPORT}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
