"""The optimization ladder: every kernel at every grid size, one and two threads, through the Go sweep
runner and the SQL in sql/bench.sql; then the memory-bandwidth bound each is compared with."""
from __future__ import annotations

import json
import sys

from common import ARTIFACTS, save

from pylbm import cases, runner
from pylbm.analysis import Benchmarks

SIZES = (64, 128, 256, 512, 1024, 2048)
REPEATS = 5
TARGET_UPDATES = 2.5e7       # per run for the legacy code; faster kernels get more steps for the same wall time


def plan() -> dict:
    kernels = runner.kernels()
    runs = []
    for n in SIZES:
        path = cases.cavity(n, 100).write(ARTIFACTS / f"bench{n}.case")
        nodes = n * n

        def add(kernel, threads=1, single=False, updates=TARGET_UPDATES):
            steps = max(4, int(updates / nodes))
            label = f"{n}/{kernel}/{'float' if single else 'double'}/{threads}"
            runs.append({"label": label, "argv": runner.solve_argv(path, steps=steps, kernel=kernel, threads=threads, single=single), "tags": {}})

        add("legacy", updates=TARGET_UPDATES / 4)
        for kernel in kernels:
            fast = kernel.startswith("avx") or kernel == "auto"
            for threads in (1, 2):
                add(kernel, threads, updates=TARGET_UPDATES * (3 if fast else 1) * threads)
        for kernel in [k for k in kernels if k.startswith("avx512") or k == "auto"]:
            for threads in (1, 2):
                add(kernel, threads, single=True, updates=TARGET_UPDATES * 4 * threads)
    return {"repeats": REPEATS, "runs": runs}


def bound(bandwidth_gb: float, bytes_per_update: float) -> float:
    """Million updates per second if memory traffic were the only cost."""
    return bandwidth_gb * 1e9 / bytes_per_update / 1e6
