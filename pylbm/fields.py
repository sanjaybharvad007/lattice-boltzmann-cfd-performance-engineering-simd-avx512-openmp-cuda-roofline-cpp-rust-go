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


def read_case(path: Path | str) -> Case:
    with open(path, "rb") as f:
        magic, nx, ny, tau, gx, gy = f.readline().split()
        if magic != b"LBMCASE1":
            raise ValueError(f"{path} is not a case file")
        nx, ny = int(nx), int(ny)
        solid = np.frombuffer(f.read(nx * ny), dtype=np.uint8).reshape(ny, nx).astype(bool)
        arrays = [np.frombuffer(f.read(8 * nx * ny), dtype="<f8").reshape(ny, nx).copy() for _ in range(5)]
    return Case(float(tau), float(gx), float(gy), solid, *arrays)


@dataclass
class Field:
    steps: int
    rho: np.ndarray
    ux: np.ndarray
    uy: np.ndarray

    def write(self, path: Path | str) -> Path:
        ny, nx = self.rho.shape
        with open(path, "wb") as f:
            f.write(f"LBMFIELD1 {nx} {ny} {self.steps}\n".encode())
            for a in (self.rho, self.ux, self.uy):
                f.write(np.ascontiguousarray(a, dtype="<f8").tobytes())
        return Path(path)

    def max_difference(self, other: "Field") -> float:
        return float(max(np.abs(a - b).max() for a, b in ((self.rho, other.rho), (self.ux, other.ux), (self.uy, other.uy))))


def read_field(path: Path | str) -> Field:
    with open(path, "rb") as f:
        magic, nx, ny, steps = f.readline().split()
        if magic != b"LBMFIELD1":
            raise ValueError(f"{path} is not a field file")
        nx, ny = int(nx), int(ny)
        arrays = [np.frombuffer(f.read(8 * nx * ny), dtype="<f8").reshape(ny, nx).copy() for _ in range(3)]
    return Field(int(steps), *arrays)
