"""The demo behind `make demo`: a lid-driven cavity solved by the slowest and the fastest solver, compared
bit for bit where that is promised, checked against published data, and drawn."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pylbm import cases, runner, validate  # noqa: E402

N, STEPS = 130, 40_000


def main() -> None:
    kernels = runner.kernels()
    fastest = next(k for k in ("avx512", "avx2", "auto") if k in kernels)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        case = cases.cavity(N, 100)
        path = case.write(directory / "cavity.case")
        print(f"lid-driven cavity, {N - 2} cells across, Reynolds number 100, {STEPS} steps\n")
        print(f"{'solver':28s} {'seconds':>8s} {'MLUPS':>8s}")
        reports = {}
        for label, options in (("legacy (plain C)", dict(kernel="legacy")), ("fused (scalar C++)", dict(kernel="fused")),
                               (f"{fastest}", dict(kernel=fastest)), (f"{fastest}, 2 threads", dict(kernel=fastest, threads=2)),
                               (f"{fastest}, 2 threads, float", dict(kernel=fastest, threads=2, single=True))):
            out = directory / (label.split()[0] + str(len(reports)) + ".field")
            reports[label] = (runner.solve(path, out, steps=STEPS, **options), out)
            report = reports[label][0][0]
            print(f"{label:28s} {report['seconds']:8.2f} {report['mlups']:8.1f}")

        labels = list(reports)
        base = reports[labels[1]][1]
        print("\nlargest difference from the scalar C++ result (fieldtool diff):")
        for label in (labels[0], labels[2], labels[3], labels[4]):
            d = json.loads(runner.fieldtool("diff", base, reports[label][1], "--tolerance", "1").stdout)
            print(f"  {label:28s} {max(d['rho'], d['ux'], d['uy']):.3g}")

        field = reports[labels[3]][0][1]
        result = validate.compare_with_ghia(field, 0.1)
        print("\nhorizontal velocity on the vertical centre line, against Ghia, Ghia and Shin (1982):")
        print("  height   Ghia     here")
        for y, ghia, ours in list(zip(result["y"], result["ghia"], result["ours"]))[::2]:
            print(f"  {y:6.4f}  {ghia:+.5f} {ours:+.5f}")
        print(f"  largest difference: {result['max_abs_difference']:.4f} of the lid speed")

        picture = ROOT / "artifacts" / "demo_cavity.png"
        picture.parent.mkdir(exist_ok=True)
        runner.fieldtool("png", reports[labels[3]][1], picture, "--case", path, "--scale", "3")
        print(f"\npicture of the speed: {picture.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
