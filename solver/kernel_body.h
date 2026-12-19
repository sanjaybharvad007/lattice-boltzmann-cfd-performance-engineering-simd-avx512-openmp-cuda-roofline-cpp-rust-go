// The loop every kernel shares: for each node of a row, load the nine populations that arrive there,
// collide, store the nine that leave. `V` is the value type the loop works in (a scalar or a SIMD
// vector); what differs between kernels is V and how the result is stored.
#pragma once

#include <cstddef>

#include "lattice.h"

namespace lbm {

// A scalar as a "vector of one", so that the same loop serves scalar and SIMD kernels.
template <class Real>
struct Scalar {
    Real v;
    static constexpr int width = 1;
    static Scalar load(const Real* p) { return {*p}; }
    static Scalar broadcast(Real x) { return {x}; }
    void store(Real* p) const { *p = v; }
    friend Scalar operator+(Scalar a, Scalar b) { return {a.v + b.v}; }
    friend Scalar operator-(Scalar a, Scalar b) { return {a.v - b.v}; }
    friend Scalar operator*(Scalar a, Scalar b) { return {a.v * b.v}; }
    friend Scalar operator/(Scalar a, Scalar b) { return {a.v / b.v}; }
};

template <class Real, class V>
d2q9::Constants<V> widen(const d2q9::Constants<Real>& k) {
    d2q9::Constants<V> out;
    out.omega = V::broadcast(k.omega);
    out.one = V::broadcast(k.one), out.three = V::broadcast(k.three);
    out.four_and_half = V::broadcast(k.four_and_half), out.one_and_half = V::broadcast(k.one_and_half);
    for (int i = 0; i < d2q9::Q; i++) out.w[i] = V::broadcast(k.w[i]), out.force[i] = V::broadcast(k.force[i]);
    return out;
}

// Pull and collide nodes x0 <= x < x1 of row y. `pull` is false for the two-pass kernel, whose
// populations have already been moved into place.
template <class Real, class V, bool STREAMING_STORE = false>
inline void row_segment(const Lattice<Real>& L, const Real* const* A, Real* const* B, int y, int x0, int x1,
                        const d2q9::Constants<V>& k, bool pull) {
    const Real* src[d2q9::Q];
    Real* dst[d2q9::Q];
    for (int i = 0; i < d2q9::Q; i++) {
        src[i] = pull ? A[i] + size_t(y - d2q9::CY[i]) * L.W - d2q9::CX[i] : B[i] + size_t(y) * L.W;
        dst[i] = B[i] + size_t(y) * L.W;
    }
    for (int x = x0; x + V::width <= x1; x += V::width) {
        V f[d2q9::Q], out[d2q9::Q];
        for (int i = 0; i < d2q9::Q; i++) f[i] = V::load(src[i] + x);
        d2q9::collide(f, out, k);
        for (int i = 0; i < d2q9::Q; i++) {
            if constexpr (STREAMING_STORE) out[i].stream(dst[i] + x);
            else out[i].store(dst[i] + x);
        }
    }
}

}  // namespace lbm
