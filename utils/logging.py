"""Project logger (file + console)."""
import logging
from pathlib import Path

_LOG = Path(__file__).resolve().parents[1] / "results" / "qi_platform.log"


def get_logger(name="qi"):
    lg = logging.getLogger(name)
    if not lg.handlers:
        _LOG.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(_LOG)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        lg.addHandler(fh)
        lg.setLevel(logging.INFO)
    return lg
