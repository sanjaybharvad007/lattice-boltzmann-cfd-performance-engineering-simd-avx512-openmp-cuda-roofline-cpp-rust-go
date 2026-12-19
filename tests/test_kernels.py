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
