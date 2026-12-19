"""Run every experiment in turn. About 15 minutes on two cores; the performance sweep is most of it."""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

for name in ("exp_equivalence", "exp_validation", "exp_performance"):
    start = time.time()
    print(f"== {name}", flush=True)
    subprocess.run([sys.executable, str(HERE / f"{name}.py")], check=True)
    print(f"   {time.time() - start:.0f} s", flush=True)
