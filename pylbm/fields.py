"""The two file formats (docs/method.md, "Files"). Both are one text line followed by raw little-endian arrays,
row by row from y = 0.

case    LBMCASE1 nx ny tau gx gy\\n   solid (uint8), wall_ux, wall_uy, rho, ux, uy (float64 each)
field   LBMFIELD1 nx ny steps\\n       rho, ux, uy (float64 each)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Case:
    tau: float
    gx: float
    gy: float
    solid: np.ndarray       # (ny, nx) bool
    wall_ux: np.ndarray     # velocity of each solid node; zero for a wall at rest
    wall_uy: np.ndarray
    rho: np.ndarray         # the initial state
    ux: np.ndarray
    uy: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.solid.shape

    def write(self, path: Path | str) -> Path:
        ny, nx = self.shape
        with open(path, "wb") as f:
            f.write(f"LBMCASE1 {nx} {ny} {self.tau!r} {self.gx!r} {self.gy!r}\n".encode())
            f.write(np.ascontiguousarray(self.solid, dtype=np.uint8).tobytes())
            for a in (self.wall_ux, self.wall_uy, self.rho, self.ux, self.uy):
                f.write(np.ascontiguousarray(a, dtype="<f8").tobytes())
        return Path(path)
