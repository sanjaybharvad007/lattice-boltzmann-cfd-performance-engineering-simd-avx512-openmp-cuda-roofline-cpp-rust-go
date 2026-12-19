"""The NumPy solver and the things every implementation shares: constants, cases, file formats."""
import numpy as np
import pytest

from pylbm import cases, fields, lattice, reference


def test_the_lattice_constants_are_consistent():
    assert lattice.W.sum() == pytest.approx(1.0, abs=1e-15)
    assert (lattice.CX[lattice.OPPOSITE] == -lattice.CX).all() and (lattice.CY[lattice.OPPOSITE] == -lattice.CY).all()
    # Second moments: sum w c c = identity / 3, which is where the speed of sound squared of 1/3 comes from.
    assert (lattice.W * lattice.CX * lattice.CX).sum() == pytest.approx(1 / 3)
    assert (lattice.W * lattice.CX * lattice.CY).sum() == pytest.approx(0)
    assert lattice.tau_for(lattice.viscosity(0.73)) == pytest.approx(0.73)


def test_the_equilibrium_has_the_density_and_velocity_it_was_built_from():
    rng = np.random.default_rng(0)
    rho, ux, uy = 1 + 0.1 * rng.random((4, 5)), 0.05 * rng.standard_normal((4, 5)), 0.05 * rng.standard_normal((4, 5))
    f = lattice.equilibrium(rho, ux, uy)
    assert np.allclose(f.sum(axis=0), rho, atol=1e-15)
    assert np.allclose(np.tensordot(lattice.CX, f, 1) / rho, ux, atol=1e-15)
    assert np.allclose(np.tensordot(lattice.CY, f, 1) / rho, uy, atol=1e-15)


def test_case_and_field_files_round_trip(tmp_path):
    case = cases.cavity(12, 100)
    back = fields.read_case(case.write(tmp_path / "c.case"))
    assert back.tau == case.tau and back.shape == (12, 12)
    assert (back.solid == case.solid).all() and (back.wall_ux == case.wall_ux).all()
    field = reference.Solver(case).run(5).field()
    again = fields.read_field(field.write(tmp_path / "f.field"))
    assert again.steps == 5 and again.max_difference(field) == 0.0
    with pytest.raises(ValueError):
        fields.read_field(tmp_path / "c.case")
    with pytest.raises(ValueError):
        fields.read_case(tmp_path / "f.field")
