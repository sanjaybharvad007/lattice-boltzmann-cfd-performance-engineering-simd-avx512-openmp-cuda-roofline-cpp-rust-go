// D2Q9 constants and the collision, written once for every backend.
//
// collide() is a template over the value type: double or float for the scalar kernels, a SIMD vector
// wrapper for the AVX2 and AVX-512 kernels, and (through LBM_HOST_DEVICE) the same source in the CUDA
// kernel. The operations are written in one fixed order and the build turns floating-point contraction
// off, so every CPU backend produces the same bits.
#pragma once

#ifdef __CUDACC__
#define LBM_HOST_DEVICE __host__ __device__
#else
#define LBM_HOST_DEVICE
#endif

namespace d2q9 {

constexpr int Q = 9;
// 0 rest; 1 east, 2 north, 3 west, 4 south; 5 north-east, 6 north-west, 7 south-west, 8 south-east
constexpr int CX[Q] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
constexpr int CY[Q] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
constexpr int OPPOSITE[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
constexpr double W[Q] = {4.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36};

// What a kernel needs besides the populations, already converted to the value type.
template <class T>
struct Constants {
    T omega;       // 1 / tau
    T force[Q];    // 3 w_i (c_i . g): the body force's share for each direction
    T w[Q];
    T one, three, four_and_half, one_and_half;
};

// BGK collision plus body force: f holds the nine populations that arrived at a node, out receives the
// nine that leave it.
template <class T>
LBM_HOST_DEVICE inline void collide(const T f[Q], T out[Q], const Constants<T>& k) {
    const T rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
    const T inv = k.one / rho;
    const T ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) * inv;
    const T uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) * inv;
    const T usq = k.one_and_half * (ux * ux + uy * uy);
    const T cu[Q] = {ux - ux, ux, uy, k.one - k.one - ux, k.one - k.one - uy, ux + uy, uy - ux, k.one - k.one - ux - uy, ux - uy};
    for (int i = 0; i < Q; i++) {
        const T feq = k.w[i] * rho * (k.one + k.three * cu[i] + k.four_and_half * cu[i] * cu[i] - usq);
        out[i] = f[i] + k.omega * (feq - f[i]) + k.force[i];
    }
}

}  // namespace d2q9
