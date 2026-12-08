#pragma once

#include <cstddef>

// LBM_HD marks functions that must run on the CPU *and* on the GPU.
// Under nvcc (__CUDACC__ is defined) it becomes __host__ __device__, so the
// same function is compiled for both. With g++ or nvc++ it is empty, and the
// function is an ordinary C++ function.
#ifdef __CUDACC__
#define LBM_HD __host__ __device__
#else
#define LBM_HD
#endif

namespace lbm {

// The type of every distribution value f_i and of everything computed from
// it in the collision. double by default; float when LBM_FLOAT is defined
// (CMake option LBM_FLOAT=ON, built in its own folder build-float).
// float halves the bytes per value and runs on the fast float units of the
// GPU, but keeps only about 7 significant digits instead of about 16.
#ifdef LBM_FLOAT
using real = float;
#else
using real = double;
#endif

// Number of discrete velocities in D2Q9.
// A plain constexpr *scalar* like this may be used directly in device code.
constexpr int Q = 9;

// ---------------------------------------------------------------------------
// D2Q9 velocity set. Direction number and (cx, cy), drawn where it points:
//
//     6 (-1, 1)   2 ( 0, 1)   5 ( 1, 1)
//     3 (-1, 0)   0 ( 0, 0)   1 ( 1, 0)
//     7 (-1,-1)   4 ( 0,-1)   8 ( 1,-1)
//
// Why functions instead of constexpr arrays at namespace scope?
// A namespace-scope array lives in CPU memory only. A CUDA kernel cannot read
// it with an index that is known only at run time. Here each function holds
// its table as a *local* constexpr array. Because the function is LBM_HD, the
// compiler builds the table into the CPU version and into the GPU version, so
// cx(i) works in both places with any i. When i is a compile-time constant
// (e.g. in a fully unrolled loop), the compiler replaces cx(i) by the number.
// ---------------------------------------------------------------------------

// x component of direction i
LBM_HD inline int cx(int i) {
    constexpr int table[Q] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    return table[i];
}

// y component of direction i
LBM_HD inline int cy(int i) {
    constexpr int table[Q] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    return table[i];
}

// Weight of direction i: 4/9 for rest, 1/9 for the axes, 1/36 for diagonals.
// The fractions are computed in double and then rounded once to real.
LBM_HD inline real w(int i) {
    constexpr real table[Q] = {real(4.0 / 9.0),
                               real(1.0 / 9.0),  real(1.0 / 9.0),
                               real(1.0 / 9.0),  real(1.0 / 9.0),
                               real(1.0 / 36.0), real(1.0 / 36.0),
                               real(1.0 / 36.0), real(1.0 / 36.0)};
    return table[i];
}

// Direction pointing the opposite way (needed for bounce-back walls).
LBM_HD inline int opposite(int i) {
    constexpr int table[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
    return table[i];
}

// ---------------------------------------------------------------------------
// Memory layouts: where value f_i at cell (x, y) is stored in a flat array.
// The result is std::size_t so that large grids cannot overflow an int.
// ---------------------------------------------------------------------------

// Structure of arrays: first all f_0 of the whole grid, then all f_1, ...
// Neighbouring x of the same direction are neighbours in memory.
LBM_HD inline std::size_t idx_soa(int i, int x, int y, int nx, int ny) {
    return static_cast<std::size_t>(i) * nx * ny
         + static_cast<std::size_t>(y) * nx + x;
}

// Array of structures: the 9 values of one cell lie next to each other.
LBM_HD inline std::size_t idx_aos(int i, int x, int y, int nx, int ny) {
    (void)ny;  // not needed for AoS; kept so both functions look the same
    return (static_cast<std::size_t>(y) * nx + x) * Q + i;
}

// The one index function the solver uses. The layout is chosen at compile
// time: SoA by default, AoS when LBM_AOS is defined (CMake option LBM_AOS=ON).
LBM_HD inline std::size_t idx(int i, int x, int y, int nx, int ny) {
#ifdef LBM_AOS
    return idx_aos(i, x, y, nx, ny);
#else
    return idx_soa(i, x, y, nx, ny);
#endif
}

}  // namespace lbm
