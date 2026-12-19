#include "lattice.h"

#include <cstring>
#include <fstream>
#include <sstream>

namespace lbm {

using namespace d2q9;

bool read_case(const std::string& path, CaseData& out, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open " + path;
        return false;
    }
    std::string header;
    std::getline(in, header);
    std::istringstream fields(header);
    std::string magic;
    fields >> magic >> out.nx >> out.ny >> out.tau >> out.gx >> out.gy;
    if (!fields || magic != "LBMCASE1" || out.nx < 1 || out.ny < 1 || out.nx > 1 << 15 || out.ny > 1 << 15 || !(out.tau > 0.5)) {
        error = path + " is not a usable case file (the relaxation time must be above 0.5)";
        return false;
    }
    const size_t n = size_t(out.nx) * out.ny;
    out.solid.resize(n);
    in.read(reinterpret_cast<char*>(out.solid.data()), n);
    for (auto* a : {&out.wall_ux, &out.wall_uy, &out.rho, &out.ux, &out.uy}) {
        a->resize(n);
        in.read(reinterpret_cast<char*>(a->data()), n * sizeof(double));
    }
    if (!in) {
        error = path + " is shorter than its header says";
        return false;
    }
    return true;
}

bool write_field(const std::string& path, int nx, int ny, long steps, const std::vector<double>& rho,
                 const std::vector<double>& ux, const std::vector<double>& uy) {
    std::ofstream out(path, std::ios::binary);
    out << "LBMFIELD1 " << nx << " " << ny << " " << steps << "\n";
    for (const auto* a : {&rho, &ux, &uy}) out.write(reinterpret_cast<const char*>(a->data()), a->size() * sizeof(double));
    return bool(out);
}

template <class Real>
Lattice<Real>::Lattice(const CaseData& c) : nx(c.nx), ny(c.ny), W(c.nx + 2), H(c.ny + 2), solid(c.solid) {
    constants.omega = Real(1.0 / c.tau);
    constants.one = 1, constants.three = 3, constants.four_and_half = Real(4.5), constants.one_and_half = Real(1.5);
    for (int i = 0; i < Q; i++) {
        constants.w[i] = Real(d2q9::W[i]);
        constants.force[i] = Real(3.0 * d2q9::W[i] * (CX[i] * c.gx + CY[i] * c.gy));
    }
    const size_t cells = size_t(W) * H;
    const size_t bytes = ((cells * sizeof(Real) + 63) / 64) * 64;
    for (int copy = 0; copy < 2; copy++)
        for (int i = 0; i < Q; i++) {
            f[copy][i] = static_cast<Real*>(std::aligned_alloc(64, bytes));
            // First touch row by row from the threads that will later work on the rows.
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) f[copy][i][size_t(y) * W + x] = Real(d2q9::W[i]);
        }
    // The initial state: equilibrium for the given density and velocity; solids at rest.
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            const size_t at = size_t(y) * nx + x;
            if (solid[at]) {
                solids.push_back(index(x, y));
                continue;
            }
            const double rho = c.rho[at], ux = c.ux[at], uy = c.uy[at], usq = 1.5 * (ux * ux + uy * uy);
            for (int i = 0; i < Q; i++) {
                const double cu = CX[i] * ux + CY[i] * uy;
                f[0][i][index(x, y)] = Real(d2q9::W[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - usq));
            }
        }
    // A link for every (solid node, direction) from which some fluid node will pull.
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            const size_t at = size_t(y) * nx + x;
            if (!solid[at]) continue;
            for (int i = 1; i < Q; i++) {
                const int fx = (x + CX[i] + nx) % nx, fy = (y + CY[i] + ny) % ny;      // the node that pulls direction i from here
                if (solid[size_t(fy) * nx + fx]) continue;
                links.push_back({uint32_t(index(x, y)), uint32_t(index(fx, fy)), uint8_t(i),
                                 6.0 * d2q9::W[i] * (CX[i] * c.wall_ux[at] + CY[i] * c.wall_uy[at])});
            }
        }
}

template <class Real>
Lattice<Real>::~Lattice() {
    for (auto& copy : f)
        for (Real* a : copy) std::free(a);
}

// Halfway bounce-back, stored where the fluid node will look for it: what the fluid node sent towards
// the wall comes back reversed, plus the push of a moving wall.
template <class Real>
void Lattice<Real>::apply_links(Real* const* A) const {
    for (const Link& l : links) A[l.direction][l.solid] = Real(A[OPPOSITE[l.direction]][l.fluid] + Real(l.push));
}

template <class Real>
void Lattice<Real>::refresh_halo(Real* const* A) const {
    for (int i = 0; i < Q; i++) {
        Real* a = A[i];
        for (int y = 1; y <= ny; y++) {
            a[size_t(y) * W] = a[size_t(y) * W + nx];
            a[size_t(y) * W + nx + 1] = a[size_t(y) * W + 1];
        }
        std::memcpy(a, a + size_t(ny) * W, W * sizeof(Real));
        std::memcpy(a + size_t(ny + 1) * W, a + W, W * sizeof(Real));
    }
}

template <class Real>
void Lattice<Real>::rest_solids(Real* const* B) const {
    for (uint32_t s : solids)
        for (int i = 0; i < Q; i++) B[i][s] = constants.w[i];
}

template <class Real>
void Lattice<Real>::advance(Kernel<Real> kernel, long count, bool two_pass) {
    for (long n = 0; n < count; n++) {
        Real* const* A = f[current];
        Real* const* B = f[1 - current];
        apply_links(A);
        refresh_halo(A);
        if (two_pass) {
            // Pass 1: every population moves to its neighbour. Pass 2 (the kernel) collides B in place.
            #pragma omp parallel for schedule(static)
            for (int y = 1; y <= ny; y++)
                for (int i = 0; i < Q; i++)
                    std::memcpy(B[i] + size_t(y) * W + 1, A[i] + size_t(y - CY[i]) * W + 1 - CX[i], nx * sizeof(Real));
        }
        #pragma omp parallel for schedule(static)
        for (int y = 1; y <= ny; y++) kernel(*this, A, B, y, y + 1);
        rest_solids(B);
        current = 1 - current;
    }
    steps += count;
}

template <class Real>
void Lattice<Real>::moments(std::vector<double>& rho, std::vector<double>& ux, std::vector<double>& uy) const {
    const size_t n = size_t(nx) * ny;
    rho.assign(n, 1.0), ux.assign(n, 0.0), uy.assign(n, 0.0);
    const Real* const* A = f[current];
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            const size_t at = size_t(y) * nx + x, p = index(x, y);
            if (solid[at]) continue;
            double v[Q];
            for (int i = 0; i < Q; i++) v[i] = A[i][p];
            const double r = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7] + v[8];
            rho[at] = r;
            ux[at] = (v[1] - v[3] + v[5] - v[6] - v[7] + v[8]) / r;
            uy[at] = (v[2] - v[4] + v[5] + v[6] - v[7] - v[8]) / r;
        }
}

template <class Real>
double Lattice<Real>::mass() const {
    std::vector<double> rho, ux, uy;
    moments(rho, ux, uy);
    double total = 0;
    for (size_t at = 0; at < rho.size(); at++)
        if (!solid[at]) total += rho[at];
    return total;
}

template <class Real>
double Lattice<Real>::kinetic_energy() const {
    std::vector<double> rho, ux, uy;
    moments(rho, ux, uy);
    double total = 0;
    for (size_t at = 0; at < rho.size(); at++)
        if (!solid[at]) total += 0.5 * rho[at] * (ux[at] * ux[at] + uy[at] * uy[at]);
    return total;
}

template struct Lattice<double>;
template struct Lattice<float>;

}  // namespace lbm
