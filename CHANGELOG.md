# Changelog

## 1.0.0

* Plain C baseline solver.
* C++ solver: one collision template, structure-of-arrays lattice with halo and boundary links, eight
  kernels from scalar to AVX-512 with streaming stores, OpenMP, single and double precision, memory
  bandwidth measurement.
* NumPy reference solver; test cases written once and read by every solver.
* Rust field tool: statistics, comparison, vorticity, PNG writer.
* Go sweep runner; DuckDB queries over its records.
* CUDA port, written and never run.
* Three experiments with their results, four charts and two flow pictures.

### Changed while building

* Solid nodes first held whatever the collision produced from the values that drifted into them, and in
  the cavity those values overflowed. They now hold fluid at rest and are reset after every step.
* The viscosity fit was off by about 1% at every resolution. The last energy sample was taken after a
  shorter interval than the others (the step count was not a multiple of the sampling interval) and the
  fit assumed equal spacing. With equal spacing the error is 4e-4 at 32 points and falls by four per
  doubling.
* The compiler-vectorized kernel was slower than the scalar one. See docs/performance.md: the compiler
  had vectorized across the nine directions of one node instead of across nodes. Both versions are kept
  as kernels (`auto-generic` and `auto`).
* The memory bound was first computed from STREAM's triad figure and the kernels exceeded it by up to
  38%. Triad's stores read their destination first and STREAM does not count that. The bound now uses a
  copy with explicit streaming stores.
* The bandwidth itself measured anywhere from 17.8 to 24.7 GB/s on one thread between runs on this
  shared machine. It is now the best of three, and the bound is only applied to the one case that is
  clearly larger than the reported cache.
* The cylinder result carried a flag called "flow is unsteady" that was true for a steady wake (it only
  tested that the cross-stream velocity was non-zero). Removed.
* The Go runner took five seconds to give up on a command with a 0.3 second limit, because the killed
  shell's child still held the output pipe.
