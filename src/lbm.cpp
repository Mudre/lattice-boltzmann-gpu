#include "lbm/lbm.hpp"

namespace lbm {

// LBM_VERSION is set by CMake, so the version is written in only one place.
const char* version() { return LBM_VERSION; }

}  // namespace lbm
