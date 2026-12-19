// The fused loop left to the compiler to vectorize (this file is built with vectorization on and for the
// machine it is built on), in two forms:
//
//   fused_auto_generic   calls the shared collide() template, which works on arrays of nine values.
//                        GCC 13 does not vectorize this across nodes; it vectorizes across the nine
//                        directions inside one node instead, which turns out slower than scalar code.
//   fused_auto           the same arithmetic in the same order with nine named scalars, one row per
//                        call. This form the compiler does vectorize across nodes.
//
// Both give the same bits as every other kernel (tests/test_kernels.py).

#include "kernel_body.h"

namespace lbm {

template <class Real>
void fused_auto_generic(const Lattice<Real>& L, const Real* const* A, Real* const* B, int y0, int y1) {
    const d2q9::Constants<Real>& k = L.constants;
    for (int y = y0; y < y1; y++) {
        const Real* s[d2q9::Q];
        Real* d[d2q9::Q];
        for (int i = 0; i < d2q9::Q; i++) {
            s[i] = A[i] + size_t(y - d2q9::CY[i]) * L.W - d2q9::CX[i];
            d[i] = B[i] + size_t(y) * L.W;
        }
        // Separate restrict-qualified names tell the compiler that the eighteen arrays do not overlap.
        const Real *__restrict__ s0 = s[0], *__restrict__ s1 = s[1], *__restrict__ s2 = s[2], *__restrict__ s3 = s[3], *__restrict__ s4 = s[4],
                   *__restrict__ s5 = s[5], *__restrict__ s6 = s[6], *__restrict__ s7 = s[7], *__restrict__ s8 = s[8];
        Real *__restrict__ d0 = d[0], *__restrict__ d1 = d[1], *__restrict__ d2 = d[2], *__restrict__ d3 = d[3], *__restrict__ d4 = d[4],
             *__restrict__ d5 = d[5], *__restrict__ d6 = d[6], *__restrict__ d7 = d[7], *__restrict__ d8 = d[8];
        #pragma omp simd
        for (int x = 1; x <= L.nx; x++) {
            const Real f[d2q9::Q] = {s0[x], s1[x], s2[x], s3[x], s4[x], s5[x], s6[x], s7[x], s8[x]};
            Real out[d2q9::Q];
            d2q9::collide(f, out, k);
            d0[x] = out[0], d1[x] = out[1], d2[x] = out[2], d3[x] = out[3], d4[x] = out[4];
            d5[x] = out[5], d6[x] = out[6], d7[x] = out[7], d8[x] = out[8];
        }
    }
}

// One row with nine named scalars. The eighteen row pointers arrive as restrict-qualified parameters of
// a function that is not inlined: computed inside the caller's loop over rows, the same loop is
// rejected by the vectorizer ("complicated access pattern").
template <class Real>
__attribute__((noinline)) static void auto_row(
    const Real* __restrict__ s0, const Real* __restrict__ s1, const Real* __restrict__ s2, const Real* __restrict__ s3, const Real* __restrict__ s4,
    const Real* __restrict__ s5, const Real* __restrict__ s6, const Real* __restrict__ s7, const Real* __restrict__ s8,
    Real* __restrict__ d0, Real* __restrict__ d1, Real* __restrict__ d2, Real* __restrict__ d3, Real* __restrict__ d4,
    Real* __restrict__ d5, Real* __restrict__ d6, Real* __restrict__ d7, Real* __restrict__ d8, int nx, const d2q9::Constants<Real>& k) {
    const Real omega = k.omega, one = 1, three = 3, c45 = Real(4.5), c15 = Real(1.5), zero = 0;
    const Real w0 = k.w[0], w1 = k.w[1], w5 = k.w[5];
    const Real g0 = k.force[0], g1 = k.force[1], g2 = k.force[2], g3 = k.force[3], g4 = k.force[4], g5 = k.force[5], g6 = k.force[6],
               g7 = k.force[7], g8 = k.force[8];
    for (int x = 1; x <= nx; x++) {
        const Real f0 = s0[x], f1 = s1[x], f2 = s2[x], f3 = s3[x], f4 = s4[x], f5 = s5[x], f6 = s6[x], f7 = s7[x], f8 = s8[x];
        const Real rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
        const Real inv = one / rho;
        const Real ux = (f1 - f3 + f5 - f6 - f7 + f8) * inv;
        const Real uy = (f2 - f4 + f5 + f6 - f7 - f8) * inv;
        const Real usq = c15 * (ux * ux + uy * uy);
// The same expression, in the same order, as d2q9::collide.
#define LBM_OUT(f, w, cu, g) f + omega * (w * rho * (one + three * (cu) + c45 * (cu) * (cu) - usq) - f) + g
        d0[x] = LBM_OUT(f0, w0, ux - ux, g0);
        d1[x] = LBM_OUT(f1, w1, ux, g1);
        d2[x] = LBM_OUT(f2, w1, uy, g2);
        d3[x] = LBM_OUT(f3, w1, zero - ux, g3);
        d4[x] = LBM_OUT(f4, w1, zero - uy, g4);
        d5[x] = LBM_OUT(f5, w5, ux + uy, g5);
        d6[x] = LBM_OUT(f6, w5, uy - ux, g6);
        d7[x] = LBM_OUT(f7, w5, zero - ux - uy, g7);
        d8[x] = LBM_OUT(f8, w5, ux - uy, g8);
    }
}

template <class Real>
void fused_auto(const Lattice<Real>& L, const Real* const* A, Real* const* B, int y0, int y1) {
    for (int y = y0; y < y1; y++) {
#define LBM_SRC(i) A[i] + size_t(y - d2q9::CY[i]) * L.W - d2q9::CX[i]
#define LBM_DST(i) B[i] + size_t(y) * L.W
        auto_row<Real>(LBM_SRC(0), LBM_SRC(1), LBM_SRC(2), LBM_SRC(3), LBM_SRC(4), LBM_SRC(5), LBM_SRC(6), LBM_SRC(7), LBM_SRC(8),
                       LBM_DST(0), LBM_DST(1), LBM_DST(2), LBM_DST(3), LBM_DST(4), LBM_DST(5), LBM_DST(6), LBM_DST(7), LBM_DST(8), L.nx, L.constants);
    }
}

template void fused_auto_generic<double>(const Lattice<double>&, const double* const*, double* const*, int, int);
template void fused_auto_generic<float>(const Lattice<float>&, const float* const*, float* const*, int, int);
template void fused_auto<double>(const Lattice<double>&, const double* const*, double* const*, int, int);
template void fused_auto<float>(const Lattice<float>&, const float* const*, float* const*, int, int);

}  // namespace lbm
