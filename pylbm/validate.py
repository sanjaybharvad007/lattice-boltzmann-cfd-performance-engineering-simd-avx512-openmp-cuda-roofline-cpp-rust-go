"""What the solver is checked against: two exact solutions and one table of published numbers."""
from __future__ import annotations

import numpy as np

from .fields import Field

# Ghia, Ghia and Shin (1982), Table I, Re = 100: the horizontal velocity along the vertical line through
# the centre of the cavity, as fractions of the lid speed. y is the height as a fraction of the box.
GHIA_RE100_Y = np.array([1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000])
GHIA_RE100_U = np.array([1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581, -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.00000])


def fitted_viscosity(energy: list[float], every: int, n: int, skip: int = 2) -> float:
    """The viscosity a Taylor-Green vortex's energy decay implies: E(t) = E(0) exp(-4 nu k^2 t), k = 2 pi / n.

    The first `skip` samples are left out: the run starts from an equilibrium, which is not quite the
    state the flow settles into.
    """
    t = np.arange(len(energy)) * every
    slope = np.polyfit(t[skip:], np.log(np.asarray(energy)[skip:]), 1)[0]
    k = 2 * np.pi / n
    return float(-slope / (4 * k * k))
