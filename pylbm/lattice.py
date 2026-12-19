"""D2Q9: nine velocities on a square grid. docs/method.md gives the equations.

Direction 0 is rest, 1 to 4 are the axis neighbours (east, north, west, south), 5 to 8 the diagonals
(north-east, north-west, south-west, south-east).
"""
import numpy as np

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
OPPOSITE = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])


def viscosity(tau: float) -> float:
    """Kinematic viscosity in lattice units for relaxation time tau."""
    return (tau - 0.5) / 3.0


def tau_for(viscosity_value: float) -> float:
    return 3.0 * viscosity_value + 0.5


def equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """The nine equilibrium populations, shape (9, ny, nx)."""
    usq = 1.5 * (ux * ux + uy * uy)
    out = np.empty((9, *rho.shape))
    for i in range(9):
        cu = CX[i] * ux + CY[i] * uy
        out[i] = W[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - usq)
    return out
