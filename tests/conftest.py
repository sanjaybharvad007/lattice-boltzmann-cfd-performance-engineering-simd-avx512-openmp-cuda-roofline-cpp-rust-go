import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pytest_sessionstart(session):
    missing = [p for p in ("build/lbm", "build/lbm_legacy", "build/sweep", "fieldtool/target/release/fieldtool") if not (ROOT / p).exists()]
    if missing:
        pytest.exit(f"run `make build` first: missing {', '.join(missing)}", returncode=2)
