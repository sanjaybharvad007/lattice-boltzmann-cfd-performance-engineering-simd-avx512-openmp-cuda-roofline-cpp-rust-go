"""Is the physics right? Two exact solutions, one published table, and the conservation laws."""
from __future__ import annotations

import numpy as np
from common import ARTIFACTS, ROOT, save

from pylbm import cases, lattice, runner, validate

KERNEL = runner.kernels()[-2] if len(runner.kernels()) > 5 else "auto"      # the fastest kernel without streaming stores


def taylor_green() -> list[dict]:
    """The decay rate of a vortex array against the viscosity that was asked for, as the grid is refined."""
    rows = []
    for single in (False, True):
        for nu in (0.02, 0.1):
            for n in (32, 64, 128, 256):
                case = cases.taylor_green(n, nu, u0=0.02 * 64 / n)          # diffusive scaling: speed falls as the grid grows
                path = case.write(ARTIFACTS / "tg.case")
                e_fold = n * n / (nu * 16 * np.pi ** 2)                     # steps for the energy to fall by e
                every = max(1, int(e_fold / 20))
                report, _ = runner.solve(path, steps=40 * every, kernel=KERNEL, threads=2, single=single, energy_every=every)
                measured = validate.fitted_viscosity(report["energy"], every, n)
                rows.append({"precision": report["precision"], "viscosity": nu, "n": n, "steps": 40 * every,
                             "measured_viscosity": measured, "relative_error": measured / nu - 1,
                             "mass_drift": report["mass_after"] / report["mass_before"] - 1})
                print(rows[-1])
    return rows


def channel() -> list[dict]:
    """The velocity profile between two plates against the exact parabola, by resolution and relaxation time."""
    rows = []
    for tau in (0.6, 0.8, 1.0, 1.5):
        for ny in (10, 18, 34, 66):
            nu = lattice.viscosity(tau)
            case = cases.channel(4, ny, nu, u_max=0.02)
            path = case.write(ARTIFACTS / "channel.case")
            width = ny - 2
            steps = int(6 * width * width / nu)                             # several diffusion times
            _, field = runner.solve(path, ARTIFACTS / "channel.field", steps=steps, kernel=KERNEL)
            y, measured, shape = validate.channel_profile(field, case.gx)
            exact = shape * case.gx / (2 * nu)
            rows.append({"tau": tau, "cells_across": width, "steps": steps, "max_error_over_peak": float(np.abs(measured - exact).max() / exact.max()),
                         "peak_measured_over_exact": float(measured.max() / exact.max())})
            print(rows[-1])
    return rows


def cavity() -> list[dict]:
    """The lid-driven cavity at Reynolds number 100 against Ghia, Ghia and Shin (1982)."""
    rows = []
    for n, steps in ((66, 30_000), (130, 80_000), (258, 240_000)):
        case = cases.cavity(n, 100)
        path = case.write(ARTIFACTS / f"cavity{n}.case")
        report, field = runner.solve(path, ARTIFACTS / f"cavity{n}.field", steps=steps, kernel=KERNEL, threads=2)
        # Steady? Run 5% longer and see how much the field still moves.
        _, later = runner.solve(path, ARTIFACTS / "later.field", steps=int(steps * 1.05), kernel=KERNEL, threads=2)
        result = validate.compare_with_ghia(field, 0.1)
        rows.append({"cells_across": n - 2, "steps": steps, "tau": case.tau, "change_over_5_percent_more_steps": field.max_difference(later),
                     "mlups": report["mlups"], **result})
        print({k: v for k, v in rows[-1].items() if k not in ("y", "ghia", "ours")})
    runner.fieldtool("png", ARTIFACTS / "cavity258.field", ROOT / "results/figures/cavity_speed.png", "--case", ARTIFACTS / "cavity258.case", "--scale", "2")
    return rows


def cylinder_picture() -> dict:
    """Not a validation: a picture of the wake behind an obstacle, and a check that the run stays sane.

    The obstacle slows the flow far below the speed the force would give an empty channel, so the
    Reynolds number reached is well under the one asked for, and under the 47 or so at which a wake
    starts to shed vortices: the picture shows a steady wake.
    """
    case = cases.cylinder(600, 152, 150)
    path = case.write(ARTIFACTS / "cylinder.case")
    report, field = runner.solve(path, ARTIFACTS / "cylinder.field", steps=60_000, kernel=KERNEL, threads=2)
    runner.fieldtool("png", ARTIFACTS / "cylinder.field", ROOT / "results/figures/cylinder_vorticity.png", "--quantity", "vorticity",
                     "--case", path, "--scale", "2")
    fluid = ~case.solid
    mean_speed = float(field.ux[fluid].mean())
    diameter = 152 // 5
    return {"grid": [600, 152], "steps": 60_000, "mean_speed": mean_speed, "max_speed": float(np.hypot(field.ux, field.uy).max()),
            "reynolds_number_reached": mean_speed * diameter / lattice.viscosity(case.tau), "reynolds_number_asked_for": 150,
            "mass_drift": report["mass_after"] / report["mass_before"] - 1, "mlups": report["mlups"]}


if __name__ == "__main__":
    import json
    import sys

    (ROOT / "results/figures").mkdir(parents=True, exist_ok=True)
    parts = {"taylor_green": taylor_green, "channel": channel, "cavity": cavity, "cylinder": cylinder_picture}
    wanted = sys.argv[1:] or list(parts)            # name parts on the command line to redo only those
    path = ROOT / "results" / "validation.json"
    out = json.loads(path.read_text()) if path.exists() and sys.argv[1:] else {}
    for name in wanted:
        out[name] = parts[name]()
    save("validation", {"kernel": KERNEL, **{name: out[name] for name in parts if name in out}})
