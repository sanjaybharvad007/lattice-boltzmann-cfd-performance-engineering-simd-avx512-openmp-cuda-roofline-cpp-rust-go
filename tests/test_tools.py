"""The Rust field tool, the Go sweep runner, the SQL, and the physics checks."""
import json
import zlib

import numpy as np
import pytest

from pylbm import cases, reference, runner, validate
from pylbm.analysis import Benchmarks, statements


@pytest.fixture(scope="module")
def cavity(tmp_path_factory):
    directory = tmp_path_factory.mktemp("cavity")
    case = cases.cavity(34, 100)
    path = case.write(directory / "cavity.case")
    _, field = runner.solve(path, directory / "cavity.field", steps=4000, kernel="auto")
    return directory, case, field


def test_fieldtool_stats_agree_with_numpy(cavity):
    directory, case, field = cavity
    stats = json.loads(runner.fieldtool("stats", directory / "cavity.field").stdout)
    assert (stats["nx"], stats["ny"], stats["steps"]) == (34, 34, 4000)
    assert stats["mass"] == pytest.approx(field.rho.sum(), rel=1e-12)
    assert stats["kinetic_energy"] == pytest.approx((0.5 * field.rho * (field.ux ** 2 + field.uy ** 2)).sum(), rel=1e-12)
    assert stats["max_speed"] == pytest.approx(np.hypot(field.ux, field.uy).max(), rel=1e-12)


def test_fieldtool_diff_passes_equal_fields_and_fails_different_ones(cavity, tmp_path):
    directory, case, field = cavity
    same = runner.fieldtool("diff", directory / "cavity.field", directory / "cavity.field")
    assert same.returncode == 0 and json.loads(same.stdout)["ux"] == 0
    _, other = runner.solve(directory / "cavity.case", tmp_path / "float.field", steps=4000, kernel="auto", single=True)
    strict = runner.fieldtool("diff", directory / "cavity.field", tmp_path / "float.field")
    loose = runner.fieldtool("diff", directory / "cavity.field", tmp_path / "float.field", "--tolerance", "1e-3")
    assert strict.returncode == 1 and loose.returncode == 0
    assert json.loads(strict.stdout)["ux"] == pytest.approx(np.abs(field.ux - other.ux).max(), rel=1e-9)
    assert runner.fieldtool("diff", directory / "cavity.field", directory / "cavity.case").returncode == 2
