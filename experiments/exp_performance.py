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


def main(reuse: bool) -> None:
    records_path = ARTIFACTS / "sweep" / "bench.jsonl"
    if reuse and records_path.exists():
        # `--reuse`: analyse the records of the last sweep again without running it (about nine minutes).
        records = [json.loads(line) for line in records_path.read_text().splitlines()]
    else:
        records = runner.sweep(plan(), ARTIFACTS / "sweep", timeout="900s")
    failed = [r["label"] for r in records if not r["ok"]]
    bench = Benchmarks(ARTIFACTS / "sweep" / "bench.jsonl")
    ladder, scaling, best = bench.query("ladder"), bench.query("scaling"), bench.query("best")

    # Bandwidth is a capacity, and this machine is shared: take the best of three measurements.
    streams = {}
    for t in (1, 2):
        tries = [runner.bandwidth(threads=t, megabytes=1536) for _ in range(3)]
        streams[t] = max(tries, key=lambda r: r["stream_copy_gb_per_s"])
        streams[t]["stream_copy_gb_per_s_all_tries"] = [r["stream_copy_gb_per_s"] for r in tries]
    largest = SIZES[-1]
    at_largest = {(r["kernel"], r["precision"], r["threads"]): r["mlups"] for r in ladder if r["nx"] == largest}
    # Bytes moved per node update with two copies of the lattice: 9 populations read, 9 written, and for an
    # ordinary store the 9 destination cache lines are read first (read for ownership).
    roofline = []
    # Double precision only: in single precision the largest grid's two copies (302 MB) fit in the 504 MiB
    # level-3 cache this machine reports, so memory traffic is not what limits it.
    for precision, size in (("double", 8),):
        for threads in (1, 2):
            gb = streams[threads]["stream_copy_gb_per_s"]
            for kernel, traffic in (("avx512", 27 * size), ("avx512-nt", 18 * size)):
                measured = at_largest.get((kernel, precision, threads))
                if measured is None:
                    continue
                limit = bound(gb, traffic)
                roofline.append({"kernel": kernel, "precision": precision, "threads": threads, "bytes_per_update": traffic,
                                 "bandwidth_gb_per_s": gb, "bound_mlups": round(limit, 1), "measured_mlups": measured,
                                 "fraction_of_bound": round(measured / limit, 2)})
    save("performance", {"sizes": SIZES, "repeats": REPEATS, "executions": len(records), "failed": failed, "bandwidth": streams,
                         "ladder": ladder, "scaling": scaling, "best": best, "roofline_at_largest_grid": roofline})
    for row in ladder:
        if row["nx"] in (128, largest):
            print(row)
    for row in roofline:
        print(row)


if __name__ == "__main__":
    main(reuse="--reuse" in sys.argv)
