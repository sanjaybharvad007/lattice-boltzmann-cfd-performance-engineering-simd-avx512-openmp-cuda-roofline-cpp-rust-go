// Kernels compiled with vectorization turned off (see the Makefile): what the loop costs one node at a time.

#include "kernel_body.h"

namespace lbm {

template <class Real>
void two_pass_collide(const Lattice<Real>& L, const Real* const* A, Real* const* B, int y0, int y1) {
    const auto k = widen<Real, Scalar<Real>>(L.constants);
    for (int y = y0; y < y1; y++) row_segment<Real, Scalar<Real>>(L, A, B, y, 1, L.nx + 1, k, false);
}

template <class Real>
void fused_scalar(const Lattice<Real>& L, const Real* const* A, Real* const* B, int y0, int y1) {
    const auto k = widen<Real, Scalar<Real>>(L.constants);
    for (int y = y0; y < y1; y++) row_segment<Real, Scalar<Real>>(L, A, B, y, 1, L.nx + 1, k, true);
}

template void two_pass_collide<double>(const Lattice<double>&, const double* const*, double* const*, int, int);
template void two_pass_collide<float>(const Lattice<float>&, const float* const*, float* const*, int, int);
template void fused_scalar<double>(const Lattice<double>&, const double* const*, double* const*, int, int);
template void fused_scalar<float>(const Lattice<float>&, const float* const*, float* const*, int, int);

}  // namespace lbm
