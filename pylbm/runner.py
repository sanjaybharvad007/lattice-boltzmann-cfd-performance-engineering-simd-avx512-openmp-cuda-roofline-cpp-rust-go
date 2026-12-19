"""How to run the compiled programs."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .fields import Field, read_field

ROOT = Path(__file__).resolve().parent.parent
LBM = ROOT / "build" / "lbm"
LEGACY = ROOT / "build" / "lbm_legacy"
SWEEP = ROOT / "build" / "sweep"
FIELDTOOL = ROOT / "fieldtool" / "target" / "release" / "fieldtool"


class SolverError(Exception):
    pass


def _json_line(argv: list[str]) -> dict:
    out = subprocess.run(argv, capture_output=True, text=True)
    if out.returncode != 0:
        raise SolverError(out.stderr.strip() or f"{argv[0]} exited with {out.returncode}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def kernels() -> list[str]:
    """The kernels this build can run on this CPU, in the order of the optimization ladder."""
    out = subprocess.run([str(LBM), "kernels"], capture_output=True, text=True, check=True).stdout
    return [line.split()[0] for line in out.splitlines()]
