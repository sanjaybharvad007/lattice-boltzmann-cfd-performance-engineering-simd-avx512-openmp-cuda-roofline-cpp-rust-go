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
