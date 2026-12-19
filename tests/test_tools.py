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


def test_the_queries_summarise_a_known_set_of_records(tmp_path):
    rows = []
    for kernel, threads, values in (("legacy", 1, [10, 12, 11]), ("fused", 1, [40, 44, 42]), ("fused", 2, [80, 76, 84]), ("avx512", 1, [150, 160, 155]),
                                    ("avx512", 2, [200, 210, 190])):
        for repeat, mlups in enumerate(values):
            rows.append({"label": f"{kernel}/{threads}", "kernel": kernel, "precision": "double", "nx": 256, "ny": 256, "threads": threads,
                         "mlups": mlups, "seconds": 1.0, "repeat": repeat, "ok": True})
    rows.append({"label": "bad", "kernel": "fused", "precision": "double", "nx": 256, "ny": 256, "threads": 1, "mlups": 9999, "seconds": 1, "repeat": 9, "ok": False})
    path = tmp_path / "bench.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    bench = Benchmarks(path)
    assert list(statements()) == ["load", "medians", "ladder", "scaling", "best"]
    ladder = {(r["kernel"], r["threads"]): r for r in bench.query("ladder")}
    assert ladder[("fused", 1)]["mlups"] == 42 and ladder[("fused", 1)]["speedup_over_legacy"] == 3.82, "a failed run must not count"
    assert ladder[("avx512", 2)]["speedup_over_legacy"] == 18.18 and ladder[("legacy", 1)]["speedup_over_legacy"] == 1.0
    assert ladder[("fused", 1)]["spread"] == pytest.approx(4 / 42, abs=1e-3)
    scaling = {r["kernel"]: r["efficiency"] for r in bench.query("scaling")}
    assert scaling == {"fused": 0.95, "avx512": 0.65}
    assert bench.query("best") == [{"nx": 256, "kernel": "avx512", "precision": "double", "threads": 2, "mlups": 200.0}]


def test_channel_flow_matches_the_parabola(tmp_path):
    case = cases.channel(4, 22, 0.1, u_max=0.02)
    _, field = runner.solve(case.write(tmp_path / "c.case"), tmp_path / "c.field", steps=20000, kernel="auto")
    y, measured, shape = validate.channel_profile(field, case.gx)
    exact = shape * case.gx / (2 * 0.1)
    assert np.abs(measured - exact).max() / exact.max() < 5e-3
    assert measured.argmax() in (9, 10)


def test_the_cavity_matches_ghia_at_low_resolution(tmp_path):
    """66 nodes is coarse; the full comparison at 130 is an experiment. This guards against gross errors."""
    case = cases.cavity(66, 100)
    _, field = runner.solve(case.write(tmp_path / "c.case"), tmp_path / "c.field", steps=20000, kernel="auto", threads=2)
    result = validate.compare_with_ghia(field, 0.1)
    assert result["max_abs_difference"] < 0.02
    assert result["minimum_u"] == pytest.approx(-0.2109, abs=0.01)
    assert len(validate.GHIA_RE100_Y) == len(validate.GHIA_RE100_U) == 17


def test_the_viscosity_fit_recovers_a_known_decay():
    n, nu, every = 64, 0.013, 50
    k = 2 * np.pi / n
    energy = [3.0 * np.exp(-4 * nu * k * k * every * i) for i in range(12)]
    assert validate.fitted_viscosity(energy, every, n) == pytest.approx(nu, rel=1e-12)
