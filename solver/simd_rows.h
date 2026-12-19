// Shared by the AVX2 and AVX-512 files: a SIMD value type built from a register type and its
// intrinsics, and the row loop that uses it.
#pragma once

#include <cstdint>
#include <immintrin.h>

#include "kernel_body.h"

#define LBM_VECTOR(NAME, REAL, REG, WIDTH, PREFIX, SUFFIX)                                   \
    struct NAME {                                                                            \
        REG v;                                                                               \
        static constexpr int width = WIDTH;                                                  \
        static NAME load(const REAL* p) { return {PREFIX##_loadu_##SUFFIX(p)}; }             \
        static NAME broadcast(REAL x) { return {PREFIX##_set1_##SUFFIX(x)}; }                \
        void store(REAL* p) const { PREFIX##_storeu_##SUFFIX(p, v); }                        \
        void stream(REAL* p) const { PREFIX##_stream_##SUFFIX(p, v); }                       \
        friend NAME operator+(NAME a, NAME b) { return {PREFIX##_add_##SUFFIX(a.v, b.v)}; }  \
        friend NAME operator-(NAME a, NAME b) { return {PREFIX##_sub_##SUFFIX(a.v, b.v)}; }  \
        friend NAME operator*(NAME a, NAME b) { return {PREFIX##_mul_##SUFFIX(a.v, b.v)}; }  \
        friend NAME operator/(NAME a, NAME b) { return {PREFIX##_div_##SUFFIX(a.v, b.v)}; }  \
    };

namespace lbm {

// A row in three parts: scalar up to the first aligned address (streaming stores need alignment),
// vectors, scalar for what is left.
template <class Real, class V, bool STREAMING>
inline void simd_rows(const Lattice<Real>& L, const Real* const* A, Real* const* B, int y0, int y1) {
    const auto ks = widen<Real, Scalar<Real>>(L.constants);
    const auto kv = widen<Real, V>(L.constants);
    const int bytes = V::width * int(sizeof(Real));
    for (int y = y0; y < y1; y++) {
        int x0 = 1;
        if (STREAMING) {
            // All nine arrays start on a 64-byte boundary, so one array's address decides for all.
            while (x0 <= L.nx && (reinterpret_cast<uintptr_t>(B[0] + size_t(y) * L.W + x0) % bytes) != 0) x0++;
        }
        const int x1 = x0 + ((L.nx + 1 - x0) / V::width) * V::width;
        row_segment<Real, Scalar<Real>>(L, A, B, y, 1, x0, ks, true);
        row_segment<Real, V, STREAMING>(L, A, B, y, x0, x1, kv, true);
        row_segment<Real, Scalar<Real>>(L, A, B, y, x1, L.nx + 1, ks, true);
    }
}

}  // namespace lbm
