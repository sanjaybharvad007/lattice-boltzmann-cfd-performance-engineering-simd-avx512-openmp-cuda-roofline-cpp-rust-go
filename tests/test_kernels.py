"""The compiled solvers against the NumPy reference and against each other."""
import numpy as np
import pytest

from pylbm import cases, reference, runner
from pylbm.runner import SolverError

CASES = {
    "vortex": (lambda: cases.taylor_green(50, 0.02), 150),
    "cavity": (lambda: cases.cavity(41, 100), 200),
    "channel": (lambda: cases.channel(37, 23, 0.05), 200),
    "cylinder": (lambda: cases.cylinder(90, 43, 100), 200),
}


@pytest.fixture(scope="module")
def references(tmp_path_factory):
    directory = tmp_path_factory.mktemp("cases")
    out = {}
    for name, (make, steps) in CASES.items():
        case = make()
        out[name] = (case.write(directory / f"{name}.case"), steps, reference.Solver(case).run(steps).field())
    return out


def test_the_kernel_ladder_is_complete_on_this_machine():
    names = runner.kernels()
    assert names[:4] == ["two-pass", "fused", "auto-generic", "auto"]
    assert set(names[4:]) <= {"avx2", "avx512", "avx512-nt"}


@pytest.mark.parametrize("name", list(CASES))
def test_every_kernel_reproduces_the_numpy_reference_exactly(name, references, tmp_path):
    """Same operations in the same order, no fused multiply-add: the fields are equal to the last bit."""
    path, steps, expected = references[name]
    for kernel in runner.kernels():
        for threads in (1, 2):
            report, field = runner.solve(path, tmp_path / "out.field", steps=steps, kernel=kernel, threads=threads)
            assert field.max_difference(expected) == 0.0, (kernel, threads)
            assert report["steps"] == steps and report["kernel"] == kernel


@pytest.mark.parametrize("name", list(CASES))
def test_the_legacy_code_agrees_to_rounding(name, references, tmp_path):
    path, steps, expected = references[name]
    _, field = runner.solve(path, tmp_path / "out.field", steps=steps, kernel="legacy")
    assert 0 <= field.max_difference(expected) < 1e-15


def test_single_precision_follows_double_to_about_six_digits(references, tmp_path):
    path, steps, expected = references["cavity"]
    for kernel in runner.kernels():
        report, field = runner.solve(path, tmp_path / "out.field", steps=steps, kernel=kernel, single=True)
        assert report["precision"] == "float"
        assert 1e-9 < field.max_difference(expected) < 2e-5, kernel


def test_the_report_carries_timing_mass_and_energy(references):
    path, _, _ = references["vortex"]
    report, field = runner.solve(path, steps=100, kernel="fused", energy_every=25)
    assert field is None
    assert report["mlups"] > 1 and report["seconds"] > 0 and report["nx"] == 50
    assert report["mass_after"] == pytest.approx(report["mass_before"], rel=1e-13)
    energy = report["energy"]
    assert len(energy) == 5 and all(a > b for a, b in zip(energy, energy[1:])), "a decaying vortex loses energy at every sample"


def test_errors_are_reported_not_ignored(references, tmp_path):
    path, _, _ = references["vortex"]
    with pytest.raises(SolverError, match="no kernel named"):
        runner.solve(path, kernel="warp-drive")
    with pytest.raises(SolverError, match="cannot open"):
        runner.solve(tmp_path / "missing.case")
    bad = tmp_path / "bad.case"
    bad.write_bytes(b"LBMCASE1 4 4 0.4 0 0\n")
    with pytest.raises(SolverError, match="above 0.5"):
        runner.solve(bad)
    with pytest.raises(SolverError):
        runner.solve(bad, kernel="legacy")


def test_memory_bandwidth_is_measured_and_plausible():
    report = runner.bandwidth(threads=1, megabytes=96)
    assert 0.5 < report["copy_gb_per_s"] < 500 and 0.5 < report["triad_gb_per_s"] < 500
    assert report["check"] == 3.5, "the arrays must hold what the last pass wrote"
