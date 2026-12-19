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


def test_fieldtool_writes_a_png_that_decodes_to_the_right_picture(cavity, tmp_path):
    directory, case, field = cavity
    out = tmp_path / "speed.png"
    done = runner.fieldtool("png", directory / "cavity.field", out, "--case", directory / "cavity.case", "--scale", "3")
    assert done.returncode == 0, done.stderr
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    assert (width, height) == (102, 102)
    length = int.from_bytes(data[33:37], "big")
    raw = zlib.decompress(data[41:41 + length])          # also verifies the Adler-32 checksum
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, 1 + width * 3)
    assert (rows[:, 0] == 0).all()
    pixels = rows[:, 1:].reshape(height, width, 3)
    assert (pixels[0, 0] == [102, 102, 102]).all(), "the lid is solid: grey"
    assert pixels[4, 50].sum() < pixels[60, 50].sum(), "fast fluid under the lid is darker than the slow middle"
    assert runner.fieldtool("png", directory / "cavity.field", out, "--quantity", "colour").returncode == 2


def test_the_sweep_runner_collects_one_record_per_execution(cavity, tmp_path):
    directory, _, _ = cavity
    plan = {"repeats": 2, "runs": [
        {"label": f"{k}", "argv": runner.solve_argv(directory / "cavity.case", steps=200, kernel=k), "tags": {"case": "cavity"}}
        for k in ("legacy", "fused", "auto")] + [{"label": "broken", "argv": runner.solve_argv(directory / "nothing.case"), "tags": {}}]}
    records = runner.sweep(plan, tmp_path / "sweep")
    assert [r["label"] for r in records] == ["legacy", "fused", "auto", "broken"] * 2
    assert [r["ok"] for r in records] == [True, True, True, False] * 2
    assert all(r["case"] == "cavity" and r["mlups"] > 0 for r in records if r["ok"])
    assert "cannot open" in records[3]["error"]
