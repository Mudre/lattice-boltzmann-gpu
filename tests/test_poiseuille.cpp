#include <gtest/gtest.h>

#include "lbm/poiseuille.h"

using namespace lbm;

// The scheme is expected to be second order: doubling ny should cut the
// error by about 4. We require at least 3 to leave some room.
TEST(Poiseuille, ErrorDropsAtLeastThreeTimesFrom16To32) {
    PoiseuilleResult r16 = run_poiseuille(16);
    PoiseuilleResult r32 = run_poiseuille(32);
    ASSERT_TRUE(r16.converged);
    ASSERT_TRUE(r32.converged);

    EXPECT_GE(r16.l2_error / r32.l2_error, 3.0)
        << "error ny=16: " << r16.l2_error << ", error ny=32: " << r32.l2_error;
}
