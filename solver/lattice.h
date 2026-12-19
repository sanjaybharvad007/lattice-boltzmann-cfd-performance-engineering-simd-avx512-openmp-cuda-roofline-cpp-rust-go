// The lattice: storage, boundary bookkeeping, and the loop that advances it.
//
// Layout: nine separate arrays (structure of arrays), each (nx + 2) x (ny + 2) with a one-cell halo
// that carries the periodic wrap-around, 64-byte aligned. The stored state is the populations after
// collision.
//
// A step is: (1) write the reflected populations into the solid nodes next to fluid ("links"),
// (2) refresh the halo, (3) run a kernel over all interior nodes, which pulls and collides with no
// branch in it, (4) put the solid nodes back to rest. Steps 1, 2 and 4 touch only boundaries.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "d2q9.h"

namespace lbm {

template <class Real>
struct Lattice;

// A kernel advances rows y0 <= y < y1 (interior rows are 1..ny) from A into B.
template <class Real>
using Kernel = void (*)(const Lattice<Real>& lattice, const Real* const* A, Real* const* B, int y0, int y1);

struct Link {
    uint32_t solid;      // index of the solid node
    uint32_t fluid;      // index of the fluid node that will pull from it
    uint8_t direction;   // the direction the fluid node pulls
    double push;         // 6 w_i (c_i . wall velocity)
};

struct CaseData {
    int nx = 0, ny = 0;
    double tau = 1, gx = 0, gy = 0;
    std::vector<uint8_t> solid;
    std::vector<double> wall_ux, wall_uy, rho, ux, uy;
};

bool read_case(const std::string& path, CaseData& out, std::string& error);

template <class Real>
struct Lattice {
    int nx, ny, W, H;
    d2q9::Constants<Real> constants;
    Real* f[2][d2q9::Q];              // two copies: the current state and the one being written
    int current = 0;
    std::vector<Link> links;
    std::vector<uint32_t> solids;     // indices of all solid nodes
    std::vector<uint8_t> solid;       // nx * ny, without halo
    long steps = 0;

    explicit Lattice(const CaseData& c);
    ~Lattice();
    Lattice(const Lattice&) = delete;

    int index(int x, int y) const { return (y + 1) * W + (x + 1); }
    void advance(Kernel<Real> kernel, long count, bool two_pass);
    void moments(std::vector<double>& rho, std::vector<double>& ux, std::vector<double>& uy) const;
    double mass() const;
    double kinetic_energy() const;

  private:
    void apply_links(Real* const* A) const;
    void refresh_halo(Real* const* A) const;
    void rest_solids(Real* const* B) const;
};

struct KernelInfo {
    const char* name;
    const char* what;
    bool two_pass;       // streams into B and then collides B in place
    bool needs_avx2, needs_avx512;
};

// The kernels available for a value type on this machine and build.
template <class Real>
std::vector<std::pair<KernelInfo, Kernel<Real>>> kernels();

bool write_field(const std::string& path, int nx, int ny, long steps, const std::vector<double>& rho,
                 const std::vector<double>& ux, const std::vector<double>& uy);

}  // namespace lbm
