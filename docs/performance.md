# Performance notes

## The unit

MLUPS: million lattice-node updates per second, counting all nodes of the grid. It is the usual unit
for this kind of solver and it does not depend on the grid size, which makes kernels and grids
comparable.

## The ladder

Each rung changes one thing. `lbm kernels` lists the ones available on a machine.

| Kernel | What changed from the one before |
|---|---|
| `legacy` | The baseline: array of structures, a streaming pass and a collision pass, neighbour by modulo, wall by `if`. Plain C, `-O2`. |
| `two-pass` | Structure of arrays; halo and links instead of modulo and `if`. Still two passes over memory. Vectorization off. |
| `fused` | Pull and collide in one pass. Vectorization off. |
| `auto-generic` | The same source as `fused`, compiler vectorization on. |
| `auto` | The collision rewritten with nine named scalars, one row per call, so that the compiler vectorizes across nodes. |
| `avx2` | AVX2 intrinsics: 4 doubles (8 floats) per instruction. |
| `avx512` | AVX-512 intrinsics: 8 doubles (16 floats). |
| `avx512-nt` | AVX-512 with streaming stores, which write a cache line without reading it first. |

Every kernel can also run with two threads (rows are split between them) and in single precision.

## One collision, four backends

`solver/d2q9.h` holds the collision once, as a template over the value type. The scalar kernels
instantiate it with `double` or `float`; the AVX2 and AVX-512 kernels with a small struct that wraps a
register and overloads `+ - * /`; the CUDA file includes the same header. The build passes
`-ffp-contract=off`, so no backend may fuse a multiply and an add, and the operations are written in
one fixed order. The result is that all CPU kernels produce identical bits, which turns "is the
optimized kernel still right?" into a byte comparison.

## What the compiler would and would not vectorize

The `auto-generic` kernel is the lesson of this project. Its loop over the nodes of a row calls the
shared template, which keeps the nine populations in a small array. GCC 13 reports that it cannot
vectorize that loop and instead vectorizes *inside* one node, across the nine directions. That is
legal and slower than not vectorizing at all.

Two changes were needed before the compiler vectorized across nodes, and neither alone was enough:

1. nine named scalars instead of an array of nine;
2. the row loop in its own function with the eighteen row pointers as `restrict` parameters. With the
   pointers computed inside the caller's loop over rows, the vectorizer gave up with "complicated
   access pattern".

`-fopt-info-vec-optimized` and `-fopt-info-vec-missed` are how this was found.

## The memory bound

For grids that do not fit in cache, a step has to move every population through memory. With two copies
of the lattice, per node:

* 9 values are read;
* 9 values are written;
* with ordinary stores the 9 destination lines are first read into cache ("read for ownership").

So 27 values per update with ordinary stores and 18 with streaming stores: 216 or 144 bytes in double
precision, half that in single. If the machine moves B bytes per second, no kernel can exceed
B / 216 (or B / 144) updates per second.

B is measured by `lbm stream` as a copy with explicit streaming stores, where exactly 16 bytes move per
element. The usual STREAM "copy" and "triad" figures are also printed; they came out about 40% lower on
this machine, because they do not count the read for ownership their stores cause. Using them as B
gave "bounds" that the kernels then exceeded, which is how the miscounting was noticed.

## Caveats on every number

* A shared virtual machine with two cores. Run-to-run spread was often 10% to 30%; each configuration
  was run five times and the median is reported, with the spread next to it in the results file.
* The machine reports a 504 MiB shared level-3 cache. The largest grid (2048 x 2048, 604 MB for the two
  copies in double precision) is only just beyond it.
* Two threads is all there was. Nothing here says anything about scaling to many cores or sockets.
