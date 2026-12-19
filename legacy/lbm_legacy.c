/* The solver as a first version is usually written: one array of structures, a pass that moves the
 * populations and a pass that collides them, the neighbour found with a modulo and the wall with an if.
 * It is the baseline the kernels in solver/ are measured against, and it reads the same case files.
 *
 *   lbm_legacy CASE OUT [--steps N]      ("-" as OUT writes nothing)
 */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define Q 9
static const int cx[Q] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
static const int cy[Q] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
static const int opposite[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
static const double w[Q] = {4.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36};

static int nx, ny;
static double tau, gx, gy;
static unsigned char* solid;
static double *wall_ux, *wall_uy, *f, *f_new;

static double seconds_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void die(const char* message) {
    fprintf(stderr, "lbm_legacy: %s\n", message);
    exit(2);
}

static void moments(const double* node, double* rho, double* ux, double* uy) {
    *rho = node[0] + node[1] + node[2] + node[3] + node[4] + node[5] + node[6] + node[7] + node[8];
    *ux = (node[1] - node[3] + node[5] - node[6] - node[7] + node[8]) * (1.0 / *rho);
    *uy = (node[2] - node[4] + node[5] + node[6] - node[7] - node[8]) * (1.0 / *rho);
}

static void stream(void) {
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            if (solid[y * nx + x]) continue;
            for (int i = 0; i < Q; i++) {
                int sx = (x - cx[i] + nx) % nx, sy = (y - cy[i] + ny) % ny;
                int from = sy * nx + sx;
                if (solid[from]) /* halfway bounce-back, with the push of a moving wall */
                    f_new[(y * nx + x) * Q + i] = f[(y * nx + x) * Q + opposite[i]] + 6.0 * w[i] * (cx[i] * wall_ux[from] + cy[i] * wall_uy[from]);
                else
                    f_new[(y * nx + x) * Q + i] = f[from * Q + i];
            }
        }
}

static void collide(void) {
    double omega = 1.0 / tau;
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            double* node = &f_new[(y * nx + x) * Q];
            double* out = &f[(y * nx + x) * Q];
            if (solid[y * nx + x]) continue;
            double rho, ux, uy;
            moments(node, &rho, &ux, &uy);
            double usq = 1.5 * (ux * ux + uy * uy);
            for (int i = 0; i < Q; i++) {
                double cu = cx[i] * ux + cy[i] * uy;
                double feq = w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - usq);
                out[i] = node[i] + omega * (feq - node[i]) + 3.0 * w[i] * (cx[i] * gx + cy[i] * gy);
            }
        }
}

int main(int argc, char** argv) {
    long steps = 100;
    if (argc < 3) die("usage: lbm_legacy CASE OUT [--steps N]");
    for (int i = 3; i + 1 < argc; i += 2)
        if (strcmp(argv[i], "--steps") == 0) steps = atol(argv[i + 1]);
        else die("unknown option");

    FILE* in = fopen(argv[1], "rb");
    char magic[16];
    if (!in || fscanf(in, "%15s %d %d %lf %lf %lf", magic, &nx, &ny, &tau, &gx, &gy) != 6 || strcmp(magic, "LBMCASE1") != 0 || fgetc(in) != '\n')
        die("not a case file");
    size_t n = (size_t)nx * ny;
    solid = malloc(n);
    wall_ux = malloc(n * sizeof(double)), wall_uy = malloc(n * sizeof(double));
    double *rho0 = malloc(n * sizeof(double)), *ux0 = malloc(n * sizeof(double)), *uy0 = malloc(n * sizeof(double));
    f = malloc(n * Q * sizeof(double)), f_new = malloc(n * Q * sizeof(double));
    if (fread(solid, 1, n, in) != n || fread(wall_ux, 8, n, in) != n || fread(wall_uy, 8, n, in) != n || fread(rho0, 8, n, in) != n ||
        fread(ux0, 8, n, in) != n || fread(uy0, 8, n, in) != n)
        die("the case file is shorter than its header says");
    fclose(in);

    for (size_t at = 0; at < n; at++) {
        double usq = 1.5 * (ux0[at] * ux0[at] + uy0[at] * uy0[at]);
        for (int i = 0; i < Q; i++) {
            double cu = cx[i] * ux0[at] + cy[i] * uy0[at];
            f[at * Q + i] = solid[at] ? w[i] : w[i] * rho0[at] * (1.0 + 3.0 * cu + 4.5 * cu * cu - usq);
            f_new[at * Q + i] = w[i];
        }
    }

    double start = seconds_now();
    for (long step = 0; step < steps; step++) {
        stream();
        collide();
    }
    double seconds = seconds_now() - start;

    double mass = 0;
    for (size_t at = 0; at < n; at++) {
        double r = 1.0, ux = 0.0, uy = 0.0;
        if (!solid[at]) {
            moments(&f[at * Q], &r, &ux, &uy);
            mass += r;
        }
        rho0[at] = r, ux0[at] = ux, uy0[at] = uy;
    }
    if (strcmp(argv[2], "-") != 0) {
        FILE* out = fopen(argv[2], "wb");
        if (!out) die("cannot write the field");
        fprintf(out, "LBMFIELD1 %d %d %ld\n", nx, ny, steps);
        fwrite(rho0, 8, n, out), fwrite(ux0, 8, n, out), fwrite(uy0, 8, n, out);
        fclose(out);
    }
    printf("{\"solver\": \"legacy\", \"kernel\": \"legacy\", \"precision\": \"double\", \"nx\": %d, \"ny\": %d, \"steps\": %ld, \"threads\": 1, "
           "\"seconds\": %.6f, \"mlups\": %.3f, \"mass_after\": %.17g}\n",
           nx, ny, steps, seconds, seconds > 0 ? (double)n * steps / seconds / 1e6 : 0.0, mass);
    return 0;
}
