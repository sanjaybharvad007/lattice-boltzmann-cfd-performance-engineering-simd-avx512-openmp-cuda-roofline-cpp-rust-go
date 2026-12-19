// NOT RUN. There was no GPU and no CUDA compiler where this project was built, so this file has never
// been compiled. It is the port I would start from, written against the same layout and the same
// collide() template as the CPU kernels; treat every line as unverified until it has been built and
// its output compared with `fieldtool diff` against a CPU run.
//
// Layout on the device: the nine population arrays of each copy, (nx + 2) x (ny + 2) with a halo, as on
// the CPU. One thread per node. The four passes of a CPU step become four kernels:
//
//   apply_links    one thread per link: write the reflected population into the solid node
//   refresh_halo   one thread per halo cell
//   pull_collide   one thread per interior node: the fused kernel
//   rest_solids    one thread per solid node
//
// What I would measure first on a real device, in this order:
//   1. pull_collide alone against the bandwidth bound (docs/performance.md): 9 loads and 9 stores of
//      8 bytes per node, no read-for-ownership on a GPU, so about 144 bytes per update.
//   2. float against double: half the bytes, and on most GPUs far faster arithmetic.
//   3. whether the three small kernels matter at all; if they do, fold the halo into index arithmetic.

#include <cuda_runtime.h>

#include "../solver/d2q9.h"

template <class Real>
struct DeviceLattice {
    int nx, ny, W;
    Real* f[2][d2q9::Q];
    d2q9::Constants<Real> constants;
};

struct DeviceLink {
    unsigned solid, fluid;
    int direction;
    double push;
};

template <class Real>
__global__ void pull_collide(const Real* const A0, const Real* const A1, const Real* const A2, const Real* const A3, const Real* const A4,
                             const Real* const A5, const Real* const A6, const Real* const A7, const Real* const A8,
                             Real* const B0, Real* const B1, Real* const B2, Real* const B3, Real* const B4,
                             Real* const B5, Real* const B6, Real* const B7, Real* const B8,
                             int nx, int ny, int W, d2q9::Constants<Real> k) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (x > nx || y > ny) return;
    const Real* const A[d2q9::Q] = {A0, A1, A2, A3, A4, A5, A6, A7, A8};
    Real* const B[d2q9::Q] = {B0, B1, B2, B3, B4, B5, B6, B7, B8};
    Real f[d2q9::Q], out[d2q9::Q];
    for (int i = 0; i < d2q9::Q; i++) f[i] = A[i][size_t(y - d2q9::CY[i]) * W + x - d2q9::CX[i]];
    d2q9::collide(f, out, k);
    const size_t at = size_t(y) * W + x;
    for (int i = 0; i < d2q9::Q; i++) B[i][at] = out[i];
}

// The nine arrays of one copy are allocated as one block, array i starting at i * cells.
template <class Real>
__global__ void apply_links(Real* const A, size_t cells, const DeviceLink* links, int count) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const DeviceLink l = links[n];
    const int opposite[d2q9::Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
    A[size_t(l.direction) * cells + l.solid] = A[size_t(opposite[l.direction]) * cells + l.fluid] + Real(l.push);
}

template <class Real>
__global__ void refresh_halo(Real* const A, size_t cells, int nx, int ny, int W) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;      // 0 .. 2 * (nx + 2) + 2 * ny - 1
    const int top_bottom = 2 * W;
    for (int i = 0; i < d2q9::Q; i++) {
        Real* a = A + size_t(i) * cells;
        if (n < top_bottom) {
            // Rows are copied after the columns in the CPU code so that corners are right; here each
            // corner thread reads the diagonally opposite interior node directly.
            const int x = n % W, top = n / W;
            const int sx = x == 0 ? nx : (x == nx + 1 ? 1 : x);
            a[size_t(top ? ny + 1 : 0) * W + x] = a[size_t(top ? 1 : ny) * W + sx];
        } else if (n < top_bottom + 2 * ny) {
            const int m = n - top_bottom, y = m / 2 + 1, right = m % 2;
            a[size_t(y) * W + (right ? nx + 1 : 0)] = a[size_t(y) * W + (right ? 1 : nx)];
        }
    }
}

template <class Real>
__global__ void rest_solids(Real* const B, size_t cells, const unsigned* solids, int count) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    for (int i = 0; i < d2q9::Q; i++) B[size_t(i) * cells + solids[n]] = Real(d2q9::W[i]);
}

// One step on the device. The caller owns the buffers and swaps `current` afterwards, as on the CPU.
template <class Real>
void device_step(Real* A, Real* B, size_t cells, int nx, int ny, const d2q9::Constants<Real>& k,
                 const DeviceLink* links, int link_count, const unsigned* solids, int solid_count) {
    const int W = nx + 2;
    const int threads = 256;
    if (link_count) apply_links<Real><<<(link_count + threads - 1) / threads, threads>>>(A, cells, links, link_count);
    const int halo = 2 * W + 2 * ny;
    refresh_halo<Real><<<(halo + threads - 1) / threads, threads>>>(A, cells, nx, ny, W);
    const dim3 block(32, 8), grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y);
    pull_collide<Real><<<grid, block>>>(A, A + cells, A + 2 * cells, A + 3 * cells, A + 4 * cells, A + 5 * cells, A + 6 * cells, A + 7 * cells, A + 8 * cells,
                                        B, B + cells, B + 2 * cells, B + 3 * cells, B + 4 * cells, B + 5 * cells, B + 6 * cells, B + 7 * cells, B + 8 * cells,
                                        nx, ny, W, k);
    if (solid_count) rest_solids<Real><<<(solid_count + threads - 1) / threads, threads>>>(B, cells, solids, solid_count);
}

template void device_step<float>(float*, float*, size_t, int, int, const d2q9::Constants<float>&, const DeviceLink*, int, const unsigned*, int);
template void device_step<double>(double*, double*, size_t, int, int, const d2q9::Constants<double>&, const DeviceLink*, int, const unsigned*, int);
