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
