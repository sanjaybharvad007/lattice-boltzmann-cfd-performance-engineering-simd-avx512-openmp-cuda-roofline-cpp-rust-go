# The CUDA port (not run)

`lbm_kernel.cu` has never been compiled or executed: there was no GPU and no CUDA toolkit on the machine
this project was built on. It is included because the CPU code was laid out with this port in mind, and
because the plan for it is specific enough to be checked.

## What carries over from the CPU code, and is tested there

* **The collision.** `solver/d2q9.h` is one template used by the scalar, AVX2 and AVX-512 kernels and
  included by the `.cu` file. On the CPU all instantiations give identical bits.
* **The layout.** Nine separate arrays with a halo: the layout a GPU wants (coalesced loads), and the one
  the CPU kernels are measured with.
* **Branch-free interior.** Walls are handled by writing reflected populations into solid nodes before
  the main kernel runs, so the main kernel has no `if` on the node type. On a GPU that keeps all threads
  of a warp doing the same thing.
