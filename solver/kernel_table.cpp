// Which kernels exist in this build and can run on this CPU.

#include "lattice.h"

namespace lbm {

template <class Real> void two_pass_collide(const Lattice<Real>&, const Real* const*, Real* const*, int, int);
template <class Real> void fused_scalar(const Lattice<Real>&, const Real* const*, Real* const*, int, int);
template <class Real> void fused_auto(const Lattice<Real>&, const Real* const*, Real* const*, int, int);
template <class Real> void fused_auto_generic(const Lattice<Real>&, const Real* const*, Real* const*, int, int);

#if defined(__x86_64__)
void avx2_d(const Lattice<double>&, const double* const*, double* const*, int, int);
void avx2_f(const Lattice<float>&, const float* const*, float* const*, int, int);
void avx512_d(const Lattice<double>&, const double* const*, double* const*, int, int);
void avx512_f(const Lattice<float>&, const float* const*, float* const*, int, int);
void avx512_nt_d(const Lattice<double>&, const double* const*, double* const*, int, int);
void avx512_nt_f(const Lattice<float>&, const float* const*, float* const*, int, int);
#endif

static const KernelInfo TWO_PASS = {"two-pass", "move every population, then collide in a second sweep (scalar)", true, false, false};
static const KernelInfo FUSED = {"fused", "pull and collide in one sweep (scalar)", false, false, false};
static const KernelInfo AUTO_GENERIC = {"auto-generic", "fused, compiler vectorization on, written with the shared nine-value template", false, false, false};
static const KernelInfo AUTO = {"auto", "fused, compiler vectorization on, written with nine named scalars", false, false, false};
static const KernelInfo AVX2 = {"avx2", "fused, AVX2 intrinsics", false, true, false};
static const KernelInfo AVX512 = {"avx512", "fused, AVX-512 intrinsics", false, false, true};
static const KernelInfo AVX512_NT = {"avx512-nt", "fused, AVX-512, streaming stores that bypass the cache", false, false, true};

template <class Real>
static std::vector<std::pair<KernelInfo, Kernel<Real>>> table(Kernel<Real> avx2, Kernel<Real> avx512, Kernel<Real> avx512_nt) {
    std::vector<std::pair<KernelInfo, Kernel<Real>>> out = {
        {TWO_PASS, two_pass_collide<Real>}, {FUSED, fused_scalar<Real>}, {AUTO_GENERIC, fused_auto_generic<Real>}, {AUTO, fused_auto<Real>}};
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) out.push_back({AVX2, avx2});
    if (__builtin_cpu_supports("avx512f")) out.push_back({AVX512, avx512}), out.push_back({AVX512_NT, avx512_nt});
#else
    (void)avx2, (void)avx512, (void)avx512_nt;
#endif
    return out;
}

#if defined(__x86_64__)
template <> std::vector<std::pair<KernelInfo, Kernel<double>>> kernels<double>() { return table<double>(avx2_d, avx512_d, avx512_nt_d); }
template <> std::vector<std::pair<KernelInfo, Kernel<float>>> kernels<float>() { return table<float>(avx2_f, avx512_f, avx512_nt_f); }
#else
template <> std::vector<std::pair<KernelInfo, Kernel<double>>> kernels<double>() { return table<double>(nullptr, nullptr, nullptr); }
template <> std::vector<std::pair<KernelInfo, Kernel<float>>> kernels<float>() { return table<float>(nullptr, nullptr, nullptr); }
#endif

}  // namespace lbm
