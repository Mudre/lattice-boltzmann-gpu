// Channel flow (Poiseuille) on the GPU, compared against the exact solution.
// Usage: poiseuille_gpu <ny>
// Same output as poiseuille: two summary lines starting with '#', then CSV.

#include <cstdio>
#include <cstdlib>

#include "lbm/poiseuille_gpu.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <ny>\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int ny = std::atoi(argv[1]);
    if (ny < 2) {
        std::fprintf(stderr, "ny must be at least 2\n");
        return EXIT_FAILURE;
    }

    lbm::PoiseuilleResult r = lbm::run_poiseuille_gpu(ny);

    std::printf("# ny=%d steps=%ld converged=%s\n", r.ny, r.steps, r.converged ? "yes" : "no");
    std::printf("# l2_error=%.6e\n", r.l2_error);
    std::printf("y,u_numerical,u_exact\n");
    for (int y = 0; y < r.ny; ++y) {
        std::printf("%d,%.12e,%.12e\n", y, r.u_numerical[y], r.u_exact[y]);
    }
    return r.converged ? EXIT_SUCCESS : EXIT_FAILURE;
}
