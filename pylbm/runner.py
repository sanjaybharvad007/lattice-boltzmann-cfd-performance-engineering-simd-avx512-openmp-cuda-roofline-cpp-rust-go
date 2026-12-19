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


def solve_argv(case: Path | str, out: Path | str = "-", steps: int = 100, kernel: str = "auto", threads: int = 1, single: bool = False,
               energy_every: int = 0) -> list[str]:
    if kernel == "legacy":
        return [str(LEGACY), str(case), str(out), "--steps", str(steps)]
    argv = [str(LBM), "run", str(case), str(out), "--steps", str(steps), "--kernel", kernel, "--threads", str(threads)]
    if single:
        argv.append("--float")
    if energy_every:
        argv += ["--energy-every", str(energy_every)]
    return argv


def solve(case: Path | str, out: Path | str = "-", **options) -> tuple[dict, Field | None]:
    """Run a solver. Returns its report and, unless out is "-", the field it wrote."""
    report = _json_line(solve_argv(case, out, **options))
    return report, (None if str(out) == "-" else read_field(out))


def bandwidth(threads: int = 1, megabytes: int = 384) -> dict:
    return _json_line([str(LBM), "stream", "--mb", str(megabytes), "--threads", str(threads)])


def sweep(plan: dict, directory: Path, timeout: str = "600s") -> list[dict]:
    """Run a benchmark plan through the Go runner; returns one record per execution."""
    directory.mkdir(parents=True, exist_ok=True)
    plan_path, out_path = directory / "plan.json", directory / "bench.jsonl"
    plan_path.write_text(json.dumps(plan, indent=1))
    done = subprocess.run([str(SWEEP), "-plan", str(plan_path), "-out", str(out_path), "-timeout", timeout, "-quiet"], capture_output=True, text=True)
    if done.returncode == 2:
        raise SolverError(done.stderr.strip())
    return [json.loads(line) for line in out_path.read_text().splitlines()]


def fieldtool(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(FIELDTOOL), *map(str, args)], capture_output=True, text=True)
