// Unit tests for the solver, without a framework: build/test_solver prints one line per test and
// exits 1 if any failed.

#include <cmath>
#include <cstring>
#include <fstream>
#include <omp.h>

#include "kernel_body.h"

using namespace lbm;

static int failures = 0;

static void test(const char* name, bool ok) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

static CaseData blank(int nx, int ny, double tau = 0.8) {
    CaseData c;
    c.nx = nx, c.ny = ny, c.tau = tau;
    const size_t n = size_t(nx) * ny;
    c.solid.assign(n, 0);
    c.wall_ux.assign(n, 0), c.wall_uy.assign(n, 0), c.rho.assign(n, 1), c.ux.assign(n, 0), c.uy.assign(n, 0);
    return c;
}

// A box with a sliding lid, a block inside, and a swirl to start with: every boundary feature at once.
static CaseData busy(int nx, int ny) {
    CaseData c = blank(nx, ny, 0.7);
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            const size_t at = size_t(y) * nx + x;
            const bool border = x == 0 || y == 0 || x == nx - 1 || y == ny - 1;
            const bool block = x > nx / 3 && x < nx / 3 + 4 && y > ny / 2 && y < ny / 2 + 5;
            c.solid[at] = border || block;
            if (y == ny - 1) c.wall_ux[at] = 0.08;
            c.rho[at] = 1.0 + 0.01 * std::sin(0.3 * x) * std::cos(0.2 * y);
            c.ux[at] = 0.03 * std::sin(0.21 * y);
            c.uy[at] = -0.02 * std::cos(0.17 * x);
        }
    return c;
}

template <class Real>
static Kernel<Real> find(const char* name, bool* two_pass = nullptr) {
    for (const auto& entry : kernels<Real>())
        if (std::strcmp(entry.first.name, name) == 0) {
            if (two_pass) *two_pass = entry.first.two_pass;
            return entry.second;
        }
    return nullptr;
}

template <class Real>
static std::vector<Real> state_after(const CaseData& c, const char* kernel, long steps, int threads) {
    omp_set_num_threads(threads);
    bool two_pass = false;
    Kernel<Real> k = find<Real>(kernel, &two_pass);
    Lattice<Real> lattice(c);
    lattice.advance(k, steps, two_pass);
    std::vector<Real> out;
    for (int i = 0; i < d2q9::Q; i++)
        for (int y = 0; y < c.ny; y++)
            for (int x = 0; x < c.nx; x++)
                out.push_back(c.solid[size_t(y) * c.nx + x] ? Real(0) : lattice.f[lattice.current][i][lattice.index(x, y)]);
    return out;
}

static d2q9::Constants<Scalar<double>> constants(double omega, double gx, double gy) {
    d2q9::Constants<double> k;
    k.omega = omega, k.one = 1, k.three = 3, k.four_and_half = 4.5, k.one_and_half = 1.5;
    for (int i = 0; i < d2q9::Q; i++) k.w[i] = d2q9::W[i], k.force[i] = 3.0 * d2q9::W[i] * (d2q9::CX[i] * gx + d2q9::CY[i] * gy);
    return widen<double, Scalar<double>>(k);
}

static void moments(const Scalar<double> f[9], double& rho, double& mx, double& my) {
    rho = mx = my = 0;
    for (int i = 0; i < 9; i++) rho += f[i].v, mx += d2q9::CX[i] * f[i].v, my += d2q9::CY[i] * f[i].v;
}

int main() {
    using S = Scalar<double>;
    {
        bool conserved = true, forced = true;
        unsigned state = 7;
        for (int trial = 0; trial < 1000; trial++) {
            S f[9], out[9];
            for (int i = 0; i < 9; i++) {
                state = state * 1664525u + 1013904223u;
                f[i].v = d2q9::W[i] * (0.8 + 0.4 * (state >> 8) / double(1 << 24));
            }
            double r0, mx0, my0, r1, mx1, my1;
            moments(f, r0, mx0, my0);
            d2q9::collide(f, out, constants(1.0 / (0.51 + 0.002 * trial), 0, 0));
            moments(out, r1, mx1, my1);
            conserved &= std::abs(r1 - r0) < 1e-14 && std::abs(mx1 - mx0) < 1e-14 && std::abs(my1 - my0) < 1e-14;
            d2q9::collide(f, out, constants(1.3, 1e-3, -2e-3));
            moments(out, r1, mx1, my1);
            forced &= std::abs(r1 - r0) < 1e-14 && std::abs(mx1 - mx0 - 1e-3) < 1e-14 && std::abs(my1 - my0 + 2e-3) < 1e-14;
        }
        test("collision conserves mass and momentum for 1,000 random nodes", conserved);
        test("the body force adds exactly its momentum and no mass", forced);
    }
    {
        S f[9], out[9];
        const double rho = 1.07, ux = 0.05, uy = -0.03, usq = 1.5 * (ux * ux + uy * uy);
        for (int i = 0; i < 9; i++) {
            const double cu = d2q9::CX[i] * ux + d2q9::CY[i] * uy;
            f[i].v = d2q9::W[i] * rho * (1 + 3 * cu + 4.5 * cu * cu - usq);
        }
        d2q9::collide(f, out, constants(1.7, 0, 0));
        double worst = 0;
        for (int i = 0; i < 9; i++) worst = std::max(worst, std::abs(out[i].v - f[i].v));
        test("an equilibrium is left unchanged by collision", worst < 1e-15);
    }
    {
        double weights = 0;
        bool opposite = true;
        for (int i = 0; i < 9; i++) {
            weights += d2q9::W[i];
            const int o = d2q9::OPPOSITE[i];
            opposite &= d2q9::CX[o] == -d2q9::CX[i] && d2q9::CY[o] == -d2q9::CY[i] && d2q9::OPPOSITE[o] == i;
        }
        test("weights sum to one and opposite directions are opposite", std::abs(weights - 1) < 1e-15 && opposite);
    }
    {
        // Sizes chosen so that rows are not a multiple of any vector width.
        bool same = true;
        int compared = 0;
        for (auto [nx, ny] : {std::pair{37, 29}, std::pair{64, 19}, std::pair{11, 50}}) {
            const CaseData c = busy(nx, ny);
            const auto expected = state_after<double>(c, "fused", 60, 1);
            for (const auto& entry : kernels<double>())
                for (int threads : {1, 2, 3}) {
                    const auto got = state_after<double>(c, entry.first.name, 60, threads);
                    same &= got.size() == expected.size() && std::memcmp(got.data(), expected.data(), got.size() * sizeof(double)) == 0;
                    compared++;
                }
        }
        std::printf("     (%d kernel, thread-count and size combinations compared)\n", compared);
        test("every kernel gives the same bits as the scalar one, with 1, 2 and 3 threads", same && compared >= 9);
    }
    {
        const CaseData c = busy(37, 29);
        const auto d = state_after<double>(c, "fused", 60, 1);
        bool close = true;
        for (const auto& entry : kernels<float>()) {
            const auto f = state_after<float>(c, entry.first.name, 60, 2);
            for (size_t i = 0; i < d.size(); i++) close &= std::abs(f[i] - d[i]) < 2e-5;
        }
        test("the single-precision kernels stay within 2e-5 of double precision after 60 steps", close);
    }
    {
        CaseData c = busy(40, 30);
        std::fill(c.wall_ux.begin(), c.wall_ux.end(), 0.0);       // a closed box with walls at rest
        Lattice<double> lattice(c);
        const double before = lattice.mass();
        lattice.advance(find<double>("fused"), 500, false);
        test("a closed box keeps its mass to 12 digits over 500 steps", std::abs(lattice.mass() - before) / before < 1e-12);
    }
    {
        CaseData c = busy(30, 30);
        std::fill(c.wall_ux.begin(), c.wall_ux.end(), 0.0);
        std::fill(c.rho.begin(), c.rho.end(), 1.0), std::fill(c.ux.begin(), c.ux.end(), 0.0), std::fill(c.uy.begin(), c.uy.end(), 0.0);
        Lattice<double> lattice(c);
        lattice.advance(find<double>("fused"), 200, false);
        test("fluid at rest between walls at rest stays at rest", lattice.kinetic_energy() < 1e-28);
    }
    {
        // A periodic box: shifting the starting field by (5, 3) cells must shift the result and nothing else.
        const int n = 24;
        CaseData a = blank(n, n), b = blank(n, n);
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++) {
                const double ux = 0.05 * std::sin(2 * M_PI * y / n) * std::cos(4 * M_PI * x / n), rho = 1 + 0.02 * std::cos(2 * M_PI * x / n);
                a.ux[size_t(y) * n + x] = ux, a.rho[size_t(y) * n + x] = rho;
                b.ux[size_t((y + 3) % n) * n + (x + 5) % n] = ux, b.rho[size_t((y + 3) % n) * n + (x + 5) % n] = rho;
            }
        Lattice<double> la(a), lb(b);
        la.advance(find<double>("fused"), 80, false), lb.advance(find<double>("fused"), 80, false);
        std::vector<double> ra, ua, va, rb, ub, vb;
        la.moments(ra, ua, va), lb.moments(rb, ub, vb);
        double worst = 0;
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
                worst = std::max(worst, std::abs(ua[size_t(y) * n + x] - ub[size_t((y + 3) % n) * n + (x + 5) % n]));
        test("the periodic wrap-around is seamless: a shifted start gives the shifted result", worst < 1e-14);
    }
    {
        CaseData c = blank(9, 9);
        c.solid[4 * 9 + 4] = 1;
        Lattice<double> one(c);
        CaseData wall = blank(9, 9);
        for (int x = 0; x < 9; x++) wall.solid[x] = 1;
        Lattice<double> row(wall);
        // A full row in a periodic box is seen from both sides: 3 directions up, 3 down, for each of 9 nodes.
        test("a lone solid node has 8 links; a wall row has 6 per node", one.links.size() == 8 && one.solids.size() == 1 && row.links.size() == 54);
    }
    {
        CaseData c = blank(20, 12);
        for (int x = 0; x < 20; x++) c.solid[x] = c.solid[11 * 20 + x] = 1, c.wall_ux[11 * 20 + x] = 0.05;
        Lattice<double> lattice(c);
        lattice.advance(find<double>("fused"), 300, false);
        std::vector<double> rho, ux, uy;
        lattice.moments(rho, ux, uy);
        test("a wall moving to the right drags the fluid next to it to the right", ux[10 * 20 + 5] > 0.02 && ux[1 * 20 + 5] < ux[10 * 20 + 5] && ux[1 * 20 + 5] >= 0);
    }
    {
        CaseData c;
        std::string error;
        std::ofstream("/tmp/lbm_test_bad1.case") << "LBMCASE1 4 4 0.5 0 0\n";
        std::ofstream("/tmp/lbm_test_bad2.case") << "LBMCASE1 4 4 0.8 0 0\nshort";
        std::ofstream("/tmp/lbm_test_bad3.case") << "SOMETHING 4 4 0.8 0 0\n";
        const bool a = !read_case("/tmp/lbm_test_bad1.case", c, error) && error.find("0.5") != std::string::npos;
        const bool b = !read_case("/tmp/lbm_test_bad2.case", c, error) && error.find("shorter") != std::string::npos;
        const bool d = !read_case("/tmp/lbm_test_bad3.case", c, error) && !read_case("/tmp/lbm_test_missing.case", c, error);
        test("unusable case files are refused with a reason", a && b && d);
    }
    {
        const CaseData c = busy(16, 16);
        Lattice<double> lattice(c);
        lattice.advance(find<double>("fused"), 10, false);
        std::vector<double> rho, ux, uy;
        lattice.moments(rho, ux, uy);
        const bool wrote = write_field("/tmp/lbm_test.field", 16, 16, 10, rho, ux, uy);
        std::ifstream in("/tmp/lbm_test.field", std::ios::binary);
        std::string header;
        std::getline(in, header);
        std::vector<double> back(256);
        in.read(reinterpret_cast<char*>(back.data()), 256 * 8);
        test("a field file starts with its header and holds the density first", wrote && header == "LBMFIELD1 16 16 10" && back == rho && rho[0] == 1.0);
    }
    if (failures) std::printf("%d tests FAILED\n", failures);
    else std::printf("13 tests passed\n");
    return failures ? 1 : 0;
}
