#include <iostream>

#include "lbm/lbm.hpp"

// Prints which project and which compiler a build uses, so that every
// result can later be traced back to the exact build.
int main() {
    std::cout << "Project:  " << LBM_PROJECT_NAME << '\n'
              << "Version:  " << lbm::version() << '\n'
              << "Compiler: " << LBM_CXX_COMPILER << '\n';
    return 0;
}
