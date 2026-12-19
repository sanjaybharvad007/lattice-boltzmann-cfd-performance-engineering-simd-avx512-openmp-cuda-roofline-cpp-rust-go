"""The test problems. Every solver reads the case file written here, so they all start from the same state."""
from __future__ import annotations

import numpy as np

from .fields import Case
from .lattice import tau_for


def _blank(nx: int, ny: int):
    return (np.zeros((ny, nx), dtype=bool), np.zeros((ny, nx)), np.zeros((ny, nx)), np.ones((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx)))


def taylor_green(n: int, viscosity: float, u0: float = 0.04) -> Case:
    """A decaying array of vortices in a periodic box. The exact solution decays as exp(-2 nu k^2 t)."""
    solid, wx, wy, rho, ux, uy = _blank(n, n)
    k = 2 * np.pi / n
    y, x = np.mgrid[0:n, 0:n]
    ux[:] = -u0 * np.cos(k * x) * np.sin(k * y)
    uy[:] = u0 * np.sin(k * x) * np.cos(k * y)
    rho[:] = 1.0 - 0.75 * u0 * u0 * (np.cos(2 * k * x) + np.cos(2 * k * y))
    return Case(tau_for(viscosity), 0.0, 0.0, solid, wx, wy, rho, ux, uy)


def channel(nx: int, ny: int, viscosity: float, u_max: float = 0.05) -> Case:
    """Flow between two plates, driven by a body force chosen to give a centre-line speed of u_max.

    Rows 0 and ny - 1 are solid. With halfway bounce-back the walls sit half a cell inside them, so the
    channel is ny - 2 cells wide.
    """
    solid, wx, wy, rho, ux, uy = _blank(nx, ny)
    solid[0, :] = solid[-1, :] = True
    width = ny - 2
    gx = 8.0 * viscosity * u_max / (width * width)
    return Case(tau_for(viscosity), gx, 0.0, solid, wx, wy, rho, ux, uy)
