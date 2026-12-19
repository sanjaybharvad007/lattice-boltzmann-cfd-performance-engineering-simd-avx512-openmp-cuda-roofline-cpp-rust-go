// AVX2 kernels: four doubles or eight floats at a time. Built with -mavx2; run only if the CPU has it.
#include "simd_rows.h"

namespace lbm {

LBM_VECTOR(V4d, double, __m256d, 4, _mm256, pd)
LBM_VECTOR(V8f, float, __m256, 8, _mm256, ps)

void avx2_d(const Lattice<double>& L, const double* const* A, double* const* B, int y0, int y1) { simd_rows<double, V4d, false>(L, A, B, y0, y1); }
void avx2_f(const Lattice<float>& L, const float* const* A, float* const* B, int y0, int y1) { simd_rows<float, V8f, false>(L, A, B, y0, y1); }

}  // namespace lbm
