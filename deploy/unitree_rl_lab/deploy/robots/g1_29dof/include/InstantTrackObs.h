// InstantTrack observation of one control step, built from the robot's low-level state.
// The same function as deploy/policy.py:build_obs (checked by deploy/test_obs_parity.py).
//
//   q - q0 | dq | gyro (pelvis frame) | projected gravity | previous action | first two columns of R^T R_ref
//
// R: measured pelvis orientation (IMU quaternion). R_ref: reference pelvis orientation of the observed frame, rotated
// about z by the heading alignment computed when the policy takes over.
// Part of InstantTrack (MIT License).
#pragma once

#include <cmath>
#include <vector>
#include <eigen3/Eigen/Dense>

namespace instanttrack
{

inline float yaw_of(const Eigen::Quaternionf& q_in)
{
    Eigen::Quaternionf q = q_in.normalized();
    return std::atan2(2.0f * (q.w() * q.z() + q.x() * q.y()), 1.0f - 2.0f * (q.y() * q.y() + q.z() * q.z()));
}

inline Eigen::Matrix3f rot_z(float yaw)
{
    return Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ()).toRotationMatrix();
}

// q, dq, q0, a_prev: J values in SDK motor order. quat_wxyz: IMU orientation. gyro: IMU angular velocity.
// ref_quat_wxyz: reference pelvis orientation (motion world). align_yaw: heading alignment (rad).
inline std::vector<float> build_obs(const std::vector<float>& q, const std::vector<float>& dq,
                                    const std::vector<float>& q0, const float quat_wxyz[4], const float gyro[3],
                                    const std::vector<float>& a_prev, const float ref_quat_wxyz[4], float align_yaw)
{
    const size_t J = q.size();
    Eigen::Quaternionf qr(quat_wxyz[0], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3]);
    Eigen::Quaternionf qref(ref_quat_wxyz[0], ref_quat_wxyz[1], ref_quat_wxyz[2], ref_quat_wxyz[3]);
    const Eigen::Matrix3f R = qr.normalized().toRotationMatrix();
    const Eigen::Matrix3f R_ref = rot_z(align_yaw) * qref.normalized().toRotationMatrix();
    const Eigen::Matrix3f rel = R.transpose() * R_ref;

    std::vector<float> o;
    o.reserve(3 * J + 12);
    for (size_t i = 0; i < J; ++i) o.push_back(q[i] - q0[i]);
    for (size_t i = 0; i < J; ++i) o.push_back(dq[i]);
    for (int i = 0; i < 3; ++i) o.push_back(gyro[i]);
    for (int i = 0; i < 3; ++i) o.push_back(-R(2, i));  // R^T (0, 0, -1)
    for (size_t i = 0; i < J; ++i) o.push_back(a_prev[i]);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 2; ++c) o.push_back(rel(r, c));
    return o;
}

}  // namespace instanttrack
