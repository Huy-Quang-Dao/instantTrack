// Observation parity test: reads one case per line from stdin and prints the C++ observation (InstantTrackObs.h),
// which deploy/test_obs_parity.py compares with deploy/policy.py:build_obs.
// Line: J, then q (J), dq (J), q0 (J), quat wxyz (4), gyro (3), a_prev (J), ref quat wxyz (4), align yaw (1).
// Part of InstantTrack (MIT License).
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "InstantTrackObs.h"

int main()
{
    std::string line;
    std::cout << std::setprecision(9);
    while (std::getline(std::cin, line)) {
        std::stringstream ss(line);
        int J;
        ss >> J;
        auto read = [&](int n) { std::vector<float> v(n); for (auto& x : v) ss >> x; return v; };
        auto q = read(J), dq = read(J), q0 = read(J), quat = read(4), gyro = read(3), a = read(J), ref = read(4), yaw = read(1);
        auto o = instanttrack::build_obs(q, dq, q0, quat.data(), gyro.data(), a, ref.data(), yaw[0]);
        for (size_t i = 0; i < o.size(); ++i) std::cout << (i ? " " : "") << o[i];
        std::cout << "\n";
    }
    return 0;
}
