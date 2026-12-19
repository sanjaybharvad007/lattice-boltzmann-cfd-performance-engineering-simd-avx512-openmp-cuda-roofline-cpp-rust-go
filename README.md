# Performance engineering of a lattice Boltzmann fluid solver

A fluid solver taken from a straightforward first version to one that runs roughly 10 to 38 times faster
on the same CPU, with every step measured and every optimized kernel shown to compute exactly the same thing.
It is the kind of work a developer-technology engineer does with someone's code: find where the time
goes, change the data layout, get the compiler to vectorize, compare with what the memory system
allows, and prove that nothing broke.

* **C**: the baseline, written the way a first version usually is.
* **C++**: eight kernels from scalar to AVX-512 with streaming stores, OpenMP, single and double
  precision, sharing one collision template.
* **CUDA**: the port of that template to a GPU. **Written, never compiled or run**: there was no GPU.
* **Python**: a NumPy reference solver, the test problems, validation against exact solutions and
  published data.
* **Rust**: a tool for the output fields (comparison, vorticity, pictures).
* **Go**: a benchmark runner. **SQL**: the analysis of its records.

Everything reported below was measured on one shared virtual machine with two cores of an Intel Xeon at
2.3 GHz with AVX-512, GCC 13.3. No GPU was involved in any number here.

![Flow in the lid-driven cavity](results/figures/cavity_speed.png)

*Speed in a box whose lid slides to the right, Reynolds number 100, 256 cells across. Computed by the
AVX-512 kernel and drawn by the Rust tool.*

## Results in one table

| Question | Measured |
|---|---|
| How much faster than the baseline, same precision, one thread? | 9.8 times on a 2048 x 2048 grid (129 against 13 million updates per second); 10.6 times on a 128 x 128 grid (199 against 19) |
| With two threads and single precision? | 23 times at 2048 x 2048; 38 times at 512 x 512 (616 million updates per second, the fastest configuration) |
| Do the optimized kernels compute the same thing? | 56 of 56 double-precision runs (7 kernels, 1 and 2 threads, 4 cases, 1,000 steps) are identical to the NumPy reference to the last bit |
| Does the baseline agree? | to rounding: largest difference 1.4e-17 |
| Is the physics right? | viscosity from a decaying vortex within 4e-4 at 32 points, falling four-fold per doubling; channel profile within 0.1% at 32 cells for relaxation times up to 1; cavity within 0.6% of the lid speed of Ghia et al. (1982) |
| Did the compiler vectorize the loop? | not until it was rewritten twice; left alone it produced code 30% slower than scalar |
| Do streaming stores help? | 1.5 times faster on the largest grid, 2.4 times slower on a grid that fits in cache |
| How close to the memory limit? | 75% to 88% of the bandwidth bound on the largest grid, except streaming stores with two threads (52%) |
| What does single precision cost in accuracy? | nothing visible up to 64 points per side; at 256 the vortex decay rate is off by 1% and mass drifts by 6e-4 |

## Contents

1. [Technologies](#technologies)
2. [Quick start](#quick-start)
3. [How it works](#how-it-works)
4. [Findings](#findings)
5. [What did not work](#what-did-not-work)
6. [Limitations](#limitations)
7. [What was not run](#what-was-not-run)
8. [Reproducing the results](#reproducing-the-results)
9. [Layout](#layout)
10. [Testing](#testing)
11. [References](#references)

## Technologies

| Technology | Where | Run here? |
|---|---|---|
| C99 | `legacy/`: the baseline solver | yes |
| C++17 templates | `solver/`: lattice, kernels, command-line program | yes |
| AVX2 and AVX-512 intrinsics | `solver/kernels_avx2.cpp`, `kernels_avx512.cpp` | yes |
| Streaming (non-temporal) stores | `avx512-nt` kernel, bandwidth measurement | yes |
| OpenMP | row-parallel kernels, first-touch allocation | yes (2 threads) |
| GCC vectorization reports | how the `auto` kernel was made to vectorize | yes |
| Python, NumPy | `pylbm/`: reference solver, cases, validation | yes |
| Rust | `fieldtool/`: field statistics, comparison, PNG writer with its own CRC-32 and Adler-32 | yes |
| Go | `sweep/`: benchmark runner | yes |
| SQL on DuckDB | `sql/bench.sql`: medians, ladder, scaling | yes |
| Lattice Boltzmann method (D2Q9, BGK, halfway bounce-back) | every solver | yes |
| Memory-bandwidth (roofline) bound | `lbm stream`, `docs/performance.md` | yes |
| pytest, `cargo test`, `go test` | test suites | yes |
| Matplotlib, Make | charts, build | yes |
| CUDA | `cuda/lbm_kernel.cu` | **written, never compiled or run** |
| GitHub Actions | `.github/workflows/ci.yml` | **written, never run** |

Six languages have code that ran: C, C++, Python, Rust, Go and SQL.

## Quick start

Needs GCC (or another compiler with OpenMP), Rust, Go 1.22 or later and Python 3.11 or later. On a
machine that is not x86-64 the AVX kernels are left out and the rest builds.

```bash
pip install -r requirements.txt
make build
make test     # 58 tests in four languages
make demo
```

The demo solves one cavity five ways and checks the result:

```text
solver                        seconds    MLUPS
legacy (plain C)                37.19     18.2
fused (scalar C++)              14.50     46.6
avx512                           3.45    196.2
avx512, 2 threads                2.39    282.7
avx512, 2 threads, float         1.35    501.1

largest difference from the scalar C++ result (fieldtool diff):
  legacy (plain C)             1.39e-17
  avx512                       0
  avx512, 2 threads            0
  avx512, 2 threads, float     0.000322
```

By hand:

```bash
python3 -c "from pylbm import cases; cases.cavity(258, 100).write('cavity.case')"
build/lbm kernels
build/lbm run cavity.case out.field --steps 20000 --kernel avx512 --threads 2
fieldtool/target/release/fieldtool png out.field speed.png --case cavity.case
```
