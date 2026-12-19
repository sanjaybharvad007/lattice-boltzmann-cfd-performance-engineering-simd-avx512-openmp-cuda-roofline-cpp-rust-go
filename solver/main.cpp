// lbm run CASE OUT [--steps N] [--kernel NAME] [--threads T] [--float] [--energy-every M]
//     advance a case and write the field to OUT ("-" writes nothing); prints one JSON line
// lbm kernels        the kernels this build can run on this CPU
// lbm stream [--mb N] [--threads T]
//     measure memory bandwidth, for the roofline estimate

#include <chrono>
#if defined(__x86_64__)
#include <emmintrin.h>
#endif
#include <cstring>
#include <omp.h>
#include <string>

#include "lattice.h"

using namespace lbm;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] static void fail(const std::string& message) {
    std::fprintf(stderr, "lbm: %s\n", message.c_str());
    std::exit(2);
}

template <class Real>
static int run(const CaseData& c, const std::string& out_path, long steps, const std::string& kernel_name, int threads, long energy_every) {
    Kernel<Real> kernel = nullptr;
    KernelInfo info{};
    for (const auto& entry : kernels<Real>())
        if (kernel_name == entry.first.name) info = entry.first, kernel = entry.second;
    if (!kernel) fail("no kernel named " + kernel_name + " in this build on this CPU; see `lbm kernels`");
    omp_set_num_threads(threads);
    Lattice<Real> lattice(c);
    const double mass_before = lattice.mass();
    std::string energy = "[";
    char buffer[64];
    double seconds = 0;
    for (long done = 0; done < steps;) {
        const long chunk = energy_every > 0 ? std::min(energy_every, steps - done) : steps;
        if (energy_every > 0 && done == 0) std::snprintf(buffer, sizeof buffer, "%.17g", lattice.kinetic_energy()), energy += buffer;
        const double start = now();
        lattice.advance(kernel, chunk, info.two_pass);
        seconds += now() - start;
        done += chunk;
        if (energy_every > 0) std::snprintf(buffer, sizeof buffer, ",%.17g", lattice.kinetic_energy()), energy += buffer;
    }
    energy += "]";
    std::vector<double> rho, ux, uy;
    lattice.moments(rho, ux, uy);
    if (out_path != "-" && !write_field(out_path, c.nx, c.ny, lattice.steps, rho, ux, uy)) fail("cannot write " + out_path);
    const double updates = double(c.nx) * c.ny * steps;
    std::printf("{\"solver\": \"lbm\", \"kernel\": \"%s\", \"precision\": \"%s\", \"nx\": %d, \"ny\": %d, \"steps\": %ld, \"threads\": %d, "
                "\"seconds\": %.6f, \"mlups\": %.3f, \"mass_before\": %.17g, \"mass_after\": %.17g, \"energy_every\": %ld, \"energy\": %s}\n",
                info.name, sizeof(Real) == 8 ? "double" : "float", c.nx, c.ny, steps, threads, seconds,
                seconds > 0 ? updates / seconds / 1e6 : 0.0, mass_before, lattice.mass(), energy_every, energy.c_str());
    return 0;
}

// Memory bandwidth, best of several passes.
//   "copy" (a = b) and "triad" (a = b + s * c) are counted the way STREAM counts them: bytes read by the
//   program plus bytes written. That undercounts what the memory system does if the store first has to
//   read the destination line, and the compiler is free to pick either kind of store.
//   "stream_copy" is a = b with explicit streaming stores, so exactly 16 bytes move per element. This is
//   the figure the roofline bound uses.
static int stream(long megabytes, int threads) {
    omp_set_num_threads(threads);
    const size_t n = size_t(megabytes) * 1024 * 1024 / 3 / sizeof(double);
    double* a = static_cast<double*>(std::aligned_alloc(64, ((n * 8 + 63) / 64) * 64));
    double* b = static_cast<double*>(std::aligned_alloc(64, ((n * 8 + 63) / 64) * 64));
    double* c = static_cast<double*>(std::aligned_alloc(64, ((n * 8 + 63) / 64) * 64));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) a[i] = 1.0, b[i] = 2.0, c[i] = 0.5;
    double copy = 0, triad = 0, stream_copy = 0;
    for (int pass = 0; pass < 8; pass++) {
        double start = now();
#if defined(__x86_64__)
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n / 2; i++) _mm_stream_pd(a + 2 * i, _mm_load_pd(b + 2 * i));
        _mm_sfence();
        stream_copy = std::max(stream_copy, 16.0 * (n / 2 * 2) / (now() - start));
        start = now();
#endif
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) a[i] = b[i];
        copy = std::max(copy, 16.0 * n / (now() - start));
        start = now();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
        triad = std::max(triad, 24.0 * n / (now() - start));
    }
    std::printf("{\"solver\": \"stream\", \"megabytes\": %ld, \"threads\": %d, \"stream_copy_gb_per_s\": %.3f, \"copy_gb_per_s\": %.3f, \"triad_gb_per_s\": %.3f, \"check\": %.1f}\n",
                megabytes, threads, stream_copy / 1e9, copy / 1e9, triad / 1e9, a[n / 2]);
    std::free(a), std::free(b), std::free(c);
    return 0;
}

int main(int argc, char** argv) {
    const std::string command = argc > 1 ? argv[1] : "";
    long steps = 100, megabytes = 384, energy_every = 0;
    int threads = 1;
    std::string kernel = "auto";
    bool single = false;
    std::vector<std::string> positional;
    for (int i = 2; i < argc; i++) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--float") single = true;
        else if (arg == "--steps" && has_value) steps = std::atol(argv[++i]);
        else if (arg == "--threads" && has_value) threads = std::atoi(argv[++i]);
        else if (arg == "--kernel" && has_value) kernel = argv[++i];
        else if (arg == "--mb" && has_value) megabytes = std::atol(argv[++i]);
        else if (arg == "--energy-every" && has_value) energy_every = std::atol(argv[++i]);
        else if (arg.rfind("--", 0) == 0) fail("unknown option " + arg);
        else positional.push_back(arg);
    }
    if (threads < 1 || steps < 0) fail("threads must be at least 1 and steps at least 0");
    if (command == "kernels") {
        for (const auto& entry : kernels<double>()) std::printf("%-10s %s\n", entry.first.name, entry.first.what);
        return 0;
    }
    if (command == "stream") return stream(megabytes, threads);
    if (command == "run" && positional.size() == 2) {
        CaseData c;
        std::string error;
        if (!read_case(positional[0], c, error)) fail(error);
        return single ? run<float>(c, positional[1], steps, kernel, threads, energy_every) : run<double>(c, positional[1], steps, kernel, threads, energy_every);
    }
    fail("usage: lbm run CASE OUT [--steps N] [--kernel NAME] [--threads T] [--float] [--energy-every M] | lbm kernels | lbm stream [--mb N] [--threads T]");
}
