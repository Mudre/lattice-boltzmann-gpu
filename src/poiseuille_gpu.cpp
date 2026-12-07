#include "lbm/poiseuille_gpu.h"

#include "lbm/cpu_solver.h"
#include "lbm/gpu_solver.h"

namespace lbm {

// Same loop as run_poiseuille on the CPU; only the time step runs on the GPU.
// After every step the state is downloaded for the convergence check. For
// this tiny channel (4 x ny cells) that copy is small.
PoiseuilleResult run_poiseuille_gpu(int ny, bool fused) {
    const ChannelParams p = channel_params(ny);

    Grid grid(p.nx, p.ny);
    init_equilibrium(grid, 1.0, 0.0, 0.0);  // fluid at rest, set up on the CPU
    GpuSolver gpu(grid);                     // ... and uploaded to the GPU

    PoiseuilleResult result;
    result.ny = ny;
    result.steps = 0;
    result.converged = false;

    std::vector<double> u = velocity_profile(grid, p.force);
    while (result.steps < p.max_steps) {
        if (fused) {
            gpu.fused_step(p.tau, p.force, 0.0, true);
        } else {
            gpu.collide(p.tau, p.force, 0.0);
            gpu.stream(true);
        }
        ++result.steps;
        if (result.steps % p.check_every != 0) {
            continue;  // only in float: compare u every check_every steps
        }
        if (fused) {
            // The state now holds post-collision values; stream a copy
            // of it so u is read before the collision, like below.
            gpu.download_pre_collision(grid, true);
        } else {
            gpu.download(grid);  // after stream: pre-collision values
        }

        std::vector<double> u_next = velocity_profile(grid, p.force);
        double change = max_change(u_next, u) / p.check_every;  // per step
        u = u_next;
        if (change < p.tolerance) {
            result.converged = true;
            break;
        }
    }

    result.u_numerical = u;
    compare_with_exact(result, p);
    return result;
}

}  // namespace lbm
