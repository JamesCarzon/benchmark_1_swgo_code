"""Read swgo_dsbo's config.ini, resolve the SWGOLO paths, and set up logging.

The config file is ``$SWGO_DSBO_CONFIG`` if set, otherwise ``config.ini`` at the
repository root (copy it from ``config.ini.example``). Relative paths in it are
resolved against its own directory.
"""

import configparser
import datetime
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def config_path() -> Path:
    return Path(os.environ.get("SWGO_DSBO_CONFIG", _REPO_ROOT / "config.ini")).resolve()


def load() -> configparser.ConfigParser:
    path = config_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"swgo_dsbo config not found: {path}\n"
            f"Create it with: cp {_REPO_ROOT / 'config.ini.example'} {_REPO_ROOT / 'config.ini'}"
        )
    cfg = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
    cfg.read(path)
    return cfg


def _resolve(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (config_path().parent / p).resolve()


_cfg = load()
_sw = _cfg["swgolo"]

ASSETS_DIR = _resolve(_cfg["paths"]["assets"])
DATA_DIR = _resolve(_cfg["paths"]["data"]) / _sw["subdir"]
RESULTS_DIR = _resolve(_cfg["paths"]["results"]) / _sw["subdir"]
LOG_DIR = _resolve(_cfg["paths"]["log"]) / _sw["subdir"]
ERR_DIR = _resolve(_cfg["paths"]["err"]) / _sw["subdir"]

PHOTON_FIT = ASSETS_DIR / _sw["photon_fit"]
PROTON_FIT = ASSETS_DIR / _sw["proton_fit"]
INITIAL_LAYOUT = ASSETS_DIR / _sw["initial_layout"]

N_EVENTS = _sw.getint("n_events")
N_VALIDATION = _sw.getint("n_validation")
N_BATCH = _sw.getint("n_batch")
STEPS_PER_CALL = _sw.getint("steps_per_call")
N_WORKERS = _sw.getint("n_workers", fallback=1)
SEED = _sw.getint("seed", fallback=0)
RANDOM_LAYOUT_RADIUS = _sw.getfloat("random_layout_radius", fallback=2000.0)
UNIT_RADIUS_M = _sw.getfloat("unit_radius_m", fallback=1.91)


def run_dir(set_name: str) -> Path:
    """Output directory for one run, created on demand."""
    d = RESULTS_DIR / set_name
    d.mkdir(parents=True, exist_ok=True)
    return d


class _Tee:
    """Write to a terminal stream and a log file at once."""

    def __init__(self, stream, log):
        self._stream, self._log = stream, log

    def write(self, data):
        self._stream.write(data)
        self._log.write(data)
        self._log.flush()
        return len(data)

    def flush(self):
        self._stream.flush()
        self._log.flush()

    def isatty(self):
        return self._stream.isatty()

    def fileno(self):
        return self._stream.fileno()


def start_log(name: str) -> tuple[Path, Path]:
    """Copy stdout to ``LOG_DIR/<name>.log`` and stderr to ``ERR_DIR/<name>.err``.

    Warnings, errors and uncaught tracebacks go to stderr, so they land in the
    ``.err`` file. Output still reaches the terminal; both files are appended to.
    """
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    header = f"\n===== {stamp}  {' '.join(sys.argv)}  (config: {config_path()}) =====\n"
    paths = []
    for attr, base, directory, suffix in [("stdout", sys.__stdout__, LOG_DIR, ".log"),
                                          ("stderr", sys.__stderr__, ERR_DIR, ".err")]:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}{suffix}"
        f = open(path, "a", buffering=1)
        f.write(header)
        setattr(sys, attr, _Tee(base, f))
        paths.append(path)
    return tuple(paths)
