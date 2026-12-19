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

## How it works

[docs/method.md](docs/method.md) has the equations and the file formats;
[docs/performance.md](docs/performance.md) the kernels and the memory bound.

**The method.** Each grid node holds nine numbers: how much fluid is at rest or heading to each of its
eight neighbours. A time step moves every number to the neighbour it is heading for and then lets the
nine at each node relax towards a balanced state. That is all; density and velocity are sums over the
nine. It suits this exercise because the inner loop is short, touches a lot of memory, and has an exact
answer to be checked against.

**One collision for every backend.** The relaxation is written once, as a template. The scalar kernels
use it with `double` or `float`, the SIMD kernels with a small wrapper around a vector register, and
the CUDA file includes the same header. With fused multiply-add disabled, every CPU kernel rounds the
same way, so "is the fast kernel still right?" is answered by comparing bytes.

**No branches in the hot loop.** Walls and the periodic edges are dealt with before the main loop
(reflected values are written into the wall nodes, edge values into a halo), so the loop itself is nine
loads, the collision and nine stores for every node, whatever the node is.

**One case file for every solver.** Python writes the geometry, the starting state and the parameters;
the C, C++ and NumPy solvers all read that file. They start from the same bytes.

## Findings

### 1. The ladder

![The optimization ladder](results/figures/ladder.png)

Million node updates per second, double precision, median of five runs:

| Kernel | 128 x 128 (in cache) | 2048 x 2048 (not in cache) |
|---|---|---|
| `legacy`: plain C | 18.8 | 13.2 |
| `two-pass`: arrays per direction, no branches | 40.2 (2.1x) | 30.1 (2.3x) |
| `fused`: one pass | 46.9 (2.5x) | 43.1 (3.3x) |
| `auto-generic`: compiler vectorization on, same source | 33.0 (1.8x) | 30.3 (2.3x) |
| `auto`: loop rewritten for the compiler | 161.8 (8.6x) | 81.2 (6.2x) |
| `avx2` | 149.6 (8.0x) | 89.6 (6.8x) |
| `avx512` | 198.7 (10.6x) | 87.2 (6.6x) |
| `avx512-nt`: streaming stores | 84.0 (4.5x) | 129.0 (9.8x) |
| `avx512`, 2 threads | 307.7 (16.4x) | 171.6 (13.0x) |
| `avx512`, single precision, 2 threads | 523.7 (27.9x) | 302.9 (23.0x) |

The layout change and the removal of branches are worth 2.5 to 3.3 times before any vector instruction
is used. Vectorization is worth another 3.4 to 4.2 times in cache and 2 times out of it, where memory,
not arithmetic, is the limit.

### 2. Every kernel computes the same bits

| Case | Grid | Runs identical to NumPy | Baseline C differs by | Single precision differs by |
|---|---|---|---|---|
| Taylor-Green vortex | 200 x 200 | 14 of 14 | 6.9e-18 | 1.4e-5 |
| Lid-driven cavity | 201 x 201 | 14 of 14 | 1.4e-17 | 1.3e-5 |
| Channel | 301 x 99 | 14 of 14 | 2.2e-19 | 1.3e-5 |
| Cylinder in a channel | 403 x 131 | 14 of 14 | 1.1e-19 | 1.9e-5 |

Seven kernels with one and two threads, 1,000 steps each. The grids are odd-sized on purpose, so that
rows are not a multiple of any vector width and the scalar head and tail of the SIMD loops are
exercised. The single-precision kernels are also identical to each other. The baseline is compiled
separately without the contraction flag and differs in the last bit or two.

### 3. The compiler needed two changes to the source before it vectorized the loop

Turning vectorization on for the fused loop made it **30% slower** (33.0 against 46.9 at 128 x 128).
GCC's report says why: it could not vectorize the loop over nodes, and instead vectorized inside one
node, across the nine directions.

The loop vectorizes across nodes only when (1) the nine populations are named scalars rather than a
small array, and (2) the row loop is its own function taking the eighteen row pointers as `restrict`
parameters. With only the first change the report reads "complicated access pattern" and the speed
does not move. With both, the compiler's code runs at 162 million updates per second, level with the
hand-written AVX2 kernel (150), and in the same bits.

Both versions are kept as kernels so the difference stays measurable.

### 4. Streaming stores: a win out of cache, a loss in it

![Speed against grid size](results/figures/sizes.png)

A normal store to a cache line that is not in cache reads the line first. A streaming store does not,
so a third of the memory traffic disappears: on the 2048 x 2048 grid, 129 against 87 million updates
per second. On a grid that fits in cache the same store forces every result out to memory and back:
84 against 199 at 128 x 128. The lines cross between 512 and 1024 points per side. A production code
would pick the store by grid size.

### 5. Against the memory bound

On the largest grid, per update, 216 bytes move with ordinary stores and 144 with streaming stores
(double precision). Bandwidth measured with a streaming copy: 24.7 GB/s on one thread, 42.4 GB/s on two.

| Kernel | Threads | Bound | Measured | Fraction |
|---|---|---|---|---|
| `avx512` | 1 | 114.5 | 87.2 | 76% |
| `avx512-nt` | 1 | 171.8 | 129.0 | 75% |
| `avx512` | 2 | 196.1 | 171.6 | 88% |
| `avx512-nt` | 2 | 294.2 | 153.8 | 52% |

Three of four are within a quarter of what the memory system allows, so further work on the arithmetic
would buy little on this grid. The fourth is the odd one: streaming stores gained nothing from the
second thread here (154 against 129), and its five runs spread by 60% of the median. I do not have an
explanation that I have tested; it may be the machine as much as the code.

### 6. Single precision: twice the speed, until the grid gets large

Half the bytes per node gives about twice the speed wherever memory is the limit (215 against 87 at
2048 x 2048, one thread). The accuracy cost shows in the vortex test, where the answer is known:

![Error in the decay rate](results/figures/convergence.png)

| Points per side | Double: error in viscosity | Single: error in viscosity | Single: mass drift |
|---|---|---|---|
| 32 | 4.1e-4 | 4.2e-4 | 8e-6 |
| 64 | 1.0e-4 | 1.5e-4 | 4e-5 |
| 128 | 2.6e-5 | 2.9e-4 | 1.5e-4 |
| 256 | 6.5e-6 | 1.0e-2 | 5.8e-4 |

In double precision the error falls four-fold per doubling, as a second-order method should. In single
precision it stops improving at 64 points and gets worse: finer grids mean smaller velocities and more
steps, and round-off accumulates. Mass, conserved to 12 digits in double precision, drifts.

### 7. The physics checks

* **Vortex decay**: table above; the same four-fold convergence at a viscosity of 0.1.
* **Channel flow** against the exact parabola, largest error as a fraction of the peak:

  | Relaxation time | 8 cells | 16 | 32 | 64 |
  |---|---|---|---|---|
  | 0.6 | 1.5% | 0.37% | 0.09% | 0.02% |
  | 0.8 | 0.83% | 0.20% | 0.05% | 0.01% |
  | 1.0 | 0.53% | 0.13% | 0.03% | 0.01% |
  | 1.5 | 6.9% | 1.7% | 0.42% | 0.11% |

  Second order again, with an error that depends on the relaxation time: a known property of this
  collision model with this wall treatment, and a reason not to run it at a relaxation time of 1.5 on
  a coarse grid.
* **Lid-driven cavity** against the centre-line velocities of Ghia, Ghia and Shin:

  ![Cavity centre-line profile](results/figures/cavity_profile.png)

  | Cells across | Largest difference (fraction of lid speed) | Minimum velocity (Ghia: -0.2109) |
  |---|---|---|
  | 64 | 0.0061 | -0.2079 |
  | 128 | 0.0052 | -0.2108 |
  | 256 | 0.0050 | -0.2123 |

  The difference stops shrinking at half a percent. Part of that is the comparison itself: the
  reference values are given to five digits at 17 heights and I interpolate between my nodes; part is
  that this solver is weakly compressible and the reference is not.

### 8. Two threads

On the largest grid two threads gave 1.96 to 1.98 times the speed for the scalar, compiler-vectorized
and AVX-512 kernels, which is what one expects when each thread brings its own share of memory
bandwidth. The AVX2 kernel measured 1.7 times and the streaming-store kernel 1.2 times, both with a
large spread between runs. In cache at 128 x 128 it was 1.5 to 1.9 times. Two threads is all this machine has; nothing
here says how the code scales beyond that.

## What did not work

* **Trusting the compiler flag** (finding 3).
* **STREAM's triad as the bandwidth.** The first bound came from it and the kernels beat the "bound" by
  up to 38%. Triad's own stores read their destination first, and STREAM's arithmetic does not count
  those bytes.
* **One bandwidth measurement.** On this shared machine it came out anywhere between 17.8 and 24.7 GB/s
  on one thread. The bound uses the best of three, and should be read as approximate.
* **The bound for single precision.** The machine reports a 504 MiB level-3 cache; the largest grid's
  two copies are 302 MB in single precision, so that case is not memory-bound and no bound is quoted.
* **A vortex street for the cover picture.** The cylinder case was meant to shed vortices. The obstacle
  slows the flow so much that the Reynolds number reached is 34, below the 47 or so where shedding
  starts, and the wake is steady (`results/figures/cylinder_vorticity.png`). Raising it would need a
  relaxation time too close to one half for this collision model, so I left the picture as it is.
* **A fit over unequal intervals** made the viscosity look 1% wrong at every resolution; see the
  changelog.

## Limitations

* **No GPU result.** The CUDA file is a plan in code. It has not been compiled, and the CPU numbers
  say nothing about what a GPU would do.
* **Two cores, one shared virtual machine.** Run-to-run spread was anywhere from 1% to 68% of the median depending
  on the configuration (it is recorded per row in `results/performance.json`). Differences smaller
  than about 20% between kernels should not be relied on; the AVX2 and AVX-512 kernels, for instance,
  are not distinguishable on the largest grid.
* **Two dimensions, the simplest collision model.** Production solvers are three-dimensional (19 or 27
  directions, so more memory traffic per node) and use collision models that stay stable at lower
  viscosity.
* **Two copies of the lattice.** In-place schemes that halve the memory traffic exist and are not
  implemented; on a memory-bound grid they are the next thing to try.
* **The solid nodes are updated too.** Keeping the loop branch-free means doing arithmetic on wall
  nodes and discarding it. Cheap for these geometries; wasteful for one that is mostly solid.
* **First-order forcing, weakly compressible.** Fine for the low speeds here; see finding 7.
* **The baseline is one person's idea of a first version.** A different naive code would give a
  different "times faster". The absolute numbers are the more durable result.

## What was not run

* Anything on a GPU, and the CUDA compiler on `cuda/lbm_kernel.cu`.
* The GitHub Actions workflow.
* Any machine other than this one: no ARM, no AMD, no other compiler. The build leaves the AVX kernels
  out on other architectures, but that path was not exercised.
* More than two threads, or grids larger than 2048 x 2048.
* Hardware performance counters (`perf` was not available): cache misses are inferred from timing, not
  measured.

## Reproducing the results

```bash
make build
make results        # about 15 minutes on two cores; the benchmark sweep is nine of them
```

| File | Written by |
|---|---|
| `results/equivalence.json` | `experiments/exp_equivalence.py` |
| `results/validation.json`, `results/figures/cavity_speed.png`, `cylinder_vorticity.png` | `experiments/exp_validation.py` |
| `results/performance.json` | `experiments/exp_performance.py` (`--reuse` re-analyses the last sweep) |
| the four charts in `results/figures/` | `scripts/report.py` |

The physics and equivalence results repeat exactly. The timings will not.

## Layout

```text
legacy/lbm_legacy.c     the baseline
solver/
  d2q9.h                constants and the collision template
  lattice.h/.cpp        storage, halo, boundary links, the step loop
  kernel_body.h         the row loop all kernels share
  kernels_scalar.cpp    two-pass and fused, built with vectorization off
  kernels_auto.cpp      the two compiler-vectorized variants
  kernels_avx2.cpp  kernels_avx512.cpp  simd_rows.h
  kernel_table.cpp      which kernels this CPU can run
  main.cpp              lbm run | kernels | stream
  test_solver.cpp       unit tests
cuda/                   the unrun port and what would have to be checked
pylbm/                  cases, file formats, NumPy reference, runner, validation data, SQL wrapper
fieldtool/              Rust: stats, diff, png
sweep/                  Go: benchmark runner
sql/bench.sql           medians, ladder, scaling, best
experiments/  scripts/  tests/  docs/  results/
```

About 3,200 lines of code and tests.

## Testing

| Suite | Tests | Covers |
|---|---|---|
| C++ (`build/test_solver`) | 13 | conservation in the collision, equilibrium is a fixed point, all kernels bit-identical over 63 kernel, thread and size combinations, mass in a closed box, rest stays rest, seamless periodic wrap, link counts, moving wall, bad files |
| Rust (`cargo test`) | 11 | file parsing and damaged files, vorticity of rotation and shear, CRC-32 and Adler-32 check values, PNG structure and block splitting, colour scales, picture orientation |
| Go (`go test`) | 6 | round-robin order, tags, failures and timeouts recorded, plan validation, medians |
| Python (`pytest`) | 28 | lattice constants, cases, file round trips, the NumPy solver's conservation and decay rate, every kernel against NumPy on four cases, single precision, error reporting, the field tool (including decoding its PNG), the sweep runner, the SQL on known records, channel and cavity checks |
| **Total** | **58** | |

## References

* U. Ghia, K. N. Ghia, C. T. Shin, "High-Re solutions for incompressible flow using the Navier-Stokes
  equations and a multigrid method", Journal of Computational Physics 48, 1982.
* T. Krüger et al., "The Lattice Boltzmann Method: Principles and Practice", Springer, 2017.
* P. L. Bhatnagar, E. P. Gross, M. Krook, "A model for collision processes in gases", Physical Review
  94, 1954.
* G. Wellein, T. Zeiser, G. Hager, S. Donath, "On the single processor performance of simple lattice
  Boltzmann kernels", Computers and Fluids 35, 2006.
* S. Williams, A. Waterman, D. Patterson, "Roofline: an insightful visual performance model for
  multicore architectures", Communications of the ACM 52, 2009.
* J. D. McCalpin, "Memory bandwidth and machine balance in current high performance computers", 1995
  (STREAM).
