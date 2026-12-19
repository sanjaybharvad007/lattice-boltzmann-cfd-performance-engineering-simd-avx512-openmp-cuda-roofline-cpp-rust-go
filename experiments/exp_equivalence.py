"""Are the optimized kernels the same computation? Bit-for-bit comparison across kernels, thread counts
and languages, on four cases that between them use every boundary feature."""
from __future__ import annotations

from common import ARTIFACTS, save

from pylbm import cases, reference, runner

STEPS = 1000
CASES = {
    "taylor-green vortex": cases.taylor_green(200, 0.02),
    "lid-driven cavity": cases.cavity(201, 400),
    "channel": cases.channel(301, 99, 0.03),
    "cylinder in a channel": cases.cylinder(403, 131, 120),
}


def main() -> None:
    rows = []
    kernels = runner.kernels()
    for name, case in CASES.items():
        path = case.write(ARTIFACTS / "equivalence.case")
        expected = reference.Solver(case).run(STEPS).field()                # NumPy
        identical = compared = 0
        worst_double = 0.0
        for kernel in kernels:
            for threads in (1, 2):
                _, field = runner.solve(path, ARTIFACTS / "equivalence.field", steps=STEPS, kernel=kernel, threads=threads)
                difference = field.max_difference(expected)
                compared += 1
                identical += difference == 0.0
                worst_double = max(worst_double, difference)
        _, legacy = runner.solve(path, ARTIFACTS / "equivalence.field", steps=STEPS, kernel="legacy")
        single = {}
        for kernel in kernels:
            _, field = runner.solve(path, ARTIFACTS / "equivalence.field", steps=STEPS, kernel=kernel, threads=2, single=True)
            single[kernel] = field.max_difference(expected)
        rows.append({"case": name, "grid": list(case.shape[::-1]), "steps": STEPS, "double_precision_runs_compared_with_numpy": compared,
                     "identical_to_the_last_bit": identical, "largest_difference_among_them": worst_double,
                     "legacy_c_largest_difference": legacy.max_difference(expected),
                     "single_precision_largest_difference": max(single.values()),
                     "single_precision_kernels_identical_to_each_other": len(set(single.values())) == 1})
        print(rows[-1])
    save("equivalence", {"kernels": kernels, "rows": rows})


if __name__ == "__main__":
    main()
