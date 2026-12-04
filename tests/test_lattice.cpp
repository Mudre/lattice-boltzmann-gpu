#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include "lbm/lattice.h"

using namespace lbm;

// nx != ny on purpose: if nx and ny were mixed up somewhere,
// a square grid would hide the mistake.
constexpr int nx = 5;
constexpr int ny = 3;

// Checks that index_fn maps every (i, x, y) to its own slot in [0, Q*nx*ny).
// Every slot is used exactly once, so no two values share memory.
template <typename IndexFn>
void expect_unique_and_in_range(IndexFn index_fn) {
    const std::size_t size = static_cast<std::size_t>(Q) * nx * ny;
    std::vector<bool> used(size, false);

    for (int i = 0; i < Q; ++i) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                std::size_t k = index_fn(i, x, y, nx, ny);
                ASSERT_LT(k, size) << "i=" << i << " x=" << x << " y=" << y;
                EXPECT_FALSE(used[k]) << "index " << k << " used twice (i=" << i
                                      << " x=" << x << " y=" << y << ")";
                used[k] = true;
            }
        }
    }
}

TEST(Index, SoaIsUniqueAndInRange) { expect_unique_and_in_range(idx_soa); }

TEST(Index, AosIsUniqueAndInRange) { expect_unique_and_in_range(idx_aos); }

TEST(D2Q9, WeightsSumToOne) {
    double sum = 0.0;
    for (int i = 0; i < Q; ++i) {
        sum += w(i);
    }
    EXPECT_NEAR(sum, 1.0, 1e-15);
}

TEST(D2Q9, OppositeOfOppositeIsItself) {
    for (int i = 0; i < Q; ++i) {
        EXPECT_EQ(opposite(opposite(i)), i) << "i=" << i;
    }
}

TEST(D2Q9, OppositeDirectionHasNegatedVelocity) {
    for (int i = 0; i < Q; ++i) {
        EXPECT_EQ(cx(opposite(i)), -cx(i)) << "i=" << i;
        EXPECT_EQ(cy(opposite(i)), -cy(i)) << "i=" << i;
    }
}
