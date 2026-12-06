#pragma once

#include "lbm/poiseuille.h"

namespace lbm {

// The same channel flow as run_poiseuille, computed on the GPU.
// fused = false: collide() + stream(), two kernels per step.
// fused = true:  fused_step(), one kernel per step (streaming, then
//                collision); the velocity is still taken from the
//                pre-collision values, as in the two-kernel version.
PoiseuilleResult run_poiseuille_gpu(int ny, bool fused = false);

}  // namespace lbm
