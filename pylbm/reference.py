"""The solver in NumPy: one screen, no tricks. docs/method.md, "One time step".

The state is the nine populations after collision. A step pulls each population from the neighbour it
comes from (or reflects it at a wall), then collides and adds the body force.
"""
from __future__ import annotations

import numpy as np

from .fields import Case, Field
from .lattice import CX, CY, OPPOSITE, W, equilibrium


class Solver:
    def __init__(self, case: Case):
        self.case = case
        self.omega = 1.0 / case.tau
        self.f = equilibrium(case.rho, case.ux, case.uy)
        self.f[:, case.solid] = W[:, None]
        self.steps = 0

    def step(self) -> None:
        case, f = self.case, self.f
        pulled = np.empty_like(f)
        for i in range(9):
            # The neighbour this population comes from, with periodic wrap-around.
            source = np.roll(f[i], (CY[i], CX[i]), axis=(0, 1))
            from_wall = np.roll(case.solid, (CY[i], CX[i]), axis=(0, 1))
            wall_ux = np.roll(case.wall_ux, (CY[i], CX[i]), axis=(0, 1))
            wall_uy = np.roll(case.wall_uy, (CY[i], CX[i]), axis=(0, 1))
            # Halfway bounce-back: what was sent towards the wall comes back, plus the push of a moving wall.
            reflected = f[OPPOSITE[i]] + 6.0 * W[i] * (CX[i] * wall_ux + CY[i] * wall_uy)
            pulled[i] = np.where(from_wall, reflected, source)
        rho = pulled.sum(axis=0)
        inv = 1.0 / rho
        ux = (pulled[1] - pulled[3] + pulled[5] - pulled[6] - pulled[7] + pulled[8]) * inv
        uy = (pulled[2] - pulled[4] + pulled[5] + pulled[6] - pulled[7] - pulled[8]) * inv
        feq = equilibrium(rho, ux, uy)
        for i in range(9):
            force = 3.0 * W[i] * (CX[i] * case.gx + CY[i] * case.gy)
            new = pulled[i] + self.omega * (feq[i] - pulled[i]) + force
            f[i] = np.where(case.solid, W[i], new)      # solid nodes hold fluid at rest and take no part
        self.steps += 1

    def run(self, steps: int) -> "Solver":
        for _ in range(steps):
            self.step()
        return self

    def field(self) -> Field:
        """Density and velocity of the stored (post-collision) populations; zero velocity inside solids."""
        f = self.f
        rho = f.sum(axis=0)
        ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / rho
        uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho
        fluid = ~self.case.solid
        return Field(self.steps, np.where(fluid, rho, 1.0), np.where(fluid, ux, 0.0), np.where(fluid, uy, 0.0))

    def mass(self) -> float:
        return float(self.f.sum(axis=0)[~self.case.solid].sum())
