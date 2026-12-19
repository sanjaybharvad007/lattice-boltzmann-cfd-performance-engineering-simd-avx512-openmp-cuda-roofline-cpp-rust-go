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


def test_the_cases_have_the_walls_and_parameters_they_describe():
    cavity = cases.cavity(34, 100, u_lid=0.1)
    assert cavity.solid.sum() == 4 * 34 - 4 and (cavity.wall_ux[-1] == 0.1).all() and cavity.wall_ux[:-1].sum() == 0
    assert lattice.viscosity(cavity.tau) == pytest.approx(0.1 * 32 / 100)
    channel = cases.channel(10, 18, 0.05, u_max=0.04)
    assert channel.solid[0].all() and channel.solid[-1].all() and not channel.solid[1:-1].any()
    assert channel.gx == pytest.approx(8 * 0.05 * 0.04 / 16 ** 2)
    vortex = cases.taylor_green(16, 0.01)
    assert not vortex.solid.any() and abs(vortex.ux.mean()) < 1e-17 and vortex.rho.mean() == pytest.approx(1.0)
    obstacle = cases.cylinder(100, 42, 100)
    assert obstacle.solid[1:-1].sum() > 40 and not obstacle.solid[1:-1, 60:].any()


def test_a_closed_box_keeps_its_mass_and_a_periodic_one_its_momentum():
    box = reference.Solver(cases.cavity(20, 100))
    before = box.mass()
    box.run(200)
    assert box.mass() == pytest.approx(before, rel=1e-13)
    vortex = cases.taylor_green(16, 0.02)
    vortex.ux += 0.01                    # a uniform drift on top of the vortices
    solver = reference.Solver(vortex)
    momentum = lambda s: float(np.tensordot(lattice.CX, s.f, 1).sum())
    start = momentum(solver)
    assert momentum(solver.run(100)) == pytest.approx(start, rel=1e-12)


def test_a_taylor_green_vortex_decays_at_the_rate_the_viscosity_gives():
    n, nu = 32, 0.03
    solver = reference.Solver(cases.taylor_green(n, nu, u0=0.01))
    energy = lambda s: float((s.field().ux ** 2 + s.field().uy ** 2).sum())
    solver.run(100)
    first = energy(solver)
    solver.run(200)
    k = 2 * np.pi / n
    measured = -np.log(energy(solver) / first) / (4 * k * k * 200)
    assert measured == pytest.approx(nu, rel=2e-3)


def test_fluid_next_to_a_moving_wall_follows_it_and_solids_stay_at_rest():
    solver = reference.Solver(cases.cavity(16, 50)).run(300)
    field = solver.field()
    assert field.ux[-2, 8] > 0.03 and field.ux[1, 8] < 0
    assert (field.ux[solver.case.solid] == 0).all() and (field.rho[solver.case.solid] == 1).all()
    assert np.isfinite(solver.f).all()
