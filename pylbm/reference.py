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
