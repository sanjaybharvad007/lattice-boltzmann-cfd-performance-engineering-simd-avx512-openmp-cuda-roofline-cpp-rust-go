// AVX-512 kernels: eight doubles or sixteen floats at a time, with and without streaming stores.
// Built with -mavx512f; run only if the CPU has it.
#include "simd_rows.h"

namespace lbm {

LBM_VECTOR(V8d, double, __m512d, 8, _mm512, pd)
LBM_VECTOR(V16f, float, __m512, 16, _mm512, ps)

void avx512_d(const Lattice<double>& L, const double* const* A, double* const* B, int y0, int y1) { simd_rows<double, V8d, false>(L, A, B, y0, y1); }
void avx512_f(const Lattice<float>& L, const float* const* A, float* const* B, int y0, int y1) { simd_rows<float, V16f, false>(L, A, B, y0, y1); }

// A streaming store writes a full cache line without first reading it, which a normal store has to do.
void avx512_nt_d(const Lattice<double>& L, const double* const* A, double* const* B, int y0, int y1) {
    simd_rows<double, V8d, true>(L, A, B, y0, y1);
    _mm_sfence();
}
void avx512_nt_f(const Lattice<float>& L, const float* const* A, float* const* B, int y0, int y1) {
    simd_rows<float, V16f, true>(L, A, B, y0, y1);
    _mm_sfence();
}

}  // namespace lbm
