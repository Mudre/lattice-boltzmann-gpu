#include <gtest/gtest.h>

#include "lbm/physics.h"

using namespace lbm;

// A few typical states. LBM needs |u| well below the speed of sound
// (about 0.577 in lattice units), so velocities stay small.
struct State {
    double rho, ux, uy;
};
const State kStates[] = {
    {1.0, 0.0, 0.0},
    {1.0, 0.05, 0.0},
    {0.8, 0.0, -0.03},
    {1.3, 0.1, 0.07},
    {1.1, -0.08, 0.02},
};

// The 9 equilibrium values must add up to rho and to the momentum rho*u.
TEST(Equilibrium, ConservesDensityAndMomentum) {
    for (const State& s : kStates) {
        double rho = 0.0, jx = 0.0, jy = 0.0;
        for (int i = 0; i < Q; ++i) {
            double feq = equilibrium(i, s.rho, s.ux, s.uy);
            rho += feq;
            jx += feq * cx(i);
            jy += feq * cy(i);
        }
        EXPECT_NEAR(rho, s.rho, 1e-12);
        EXPECT_NEAR(jx, s.rho * s.ux, 1e-12);
        EXPECT_NEAR(jy, s.rho * s.uy, 1e-12);
    }
}

// At rest (u = 0) every bracket term except the 1 vanishes.
TEST(Equilibrium, AtRestIsWeightTimesDensity) {
    for (double rho : {0.8, 1.0, 1.3}) {
        for (int i = 0; i < Q; ++i) {
            EXPECT_DOUBLE_EQ(equilibrium(i, rho, 0.0, 0.0), w(i) * rho) << "i=" << i;
        }
    }
}

// moments() applied to an equilibrium must give back rho, ux and uy.
TEST(Moments, RecoverDensityAndVelocityFromEquilibrium) {
    for (const State& s : kStates) {
        double f[Q];
        for (int i = 0; i < Q; ++i) {
            f[i] = equilibrium(i, s.rho, s.ux, s.uy);
        }
        Moments m = moments(f);
        EXPECT_NEAR(m.rho, s.rho, 1e-12);
        EXPECT_NEAR(m.ux, s.ux, 1e-12);
        EXPECT_NEAR(m.uy, s.uy, 1e-12);
    }
}
