#pragma once

#include "lbm/poiseuille.h"

namespace lbm {

// The same channel flow as run_poiseuille, computed on the GPU.
PoiseuilleResult run_poiseuille_gpu(int ny);

}  // namespace lbm
