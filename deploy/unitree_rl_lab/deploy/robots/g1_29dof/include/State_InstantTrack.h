// FSM state that plays one exported InstantTrack policy (tools/export_onnx.py) on the G1.
// Part of InstantTrack (MIT License); runs inside Unitree's unitree_rl_lab deploy framework (Apache-2.0).
//
// Entered from Velocity (Unitree's walking policy keeps the robot balanced until then), as unitree_rl_lab's Mimic.
// Sequence after entering the state (see deploy/README.md):
//   prelude  optional (prelude_s > 0, default 0): the joint targets move from the last command to the reference pose
//            of the start frame with the FixStand gains, then hold for hold_s seconds;
//   policy   the policy gains of the ONNX metadata are set, the reference heading is aligned with the robot's IMU
//            heading, and the policy runs at 50 Hz from the robot's current pose until the end frame;
//   finish   the state hands over to `on_finish` (default Velocity).
// Safety: a fall (pelvis tilt differs from the reference's by more than max_tilt_error, as the training evaluator
// terminates, or exceeds max_tilt = 1.3 rad from vertical) or a non-finite action -> Passive (damping); lost low-level
// state -> Passive (all states); joint targets are clipped at the joint limits of the ONNX metadata.
#pragma once

#include <array>
#include <atomic>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "FSM/FSMState.h"
#include "onnxruntime_cxx_api.h"

namespace instanttrack
{

// An exported policy: inputs obs_history (1, H, O), time_step (1, 1); outputs by name.
class OnnxTrackingPolicy
{
public:
    explicit OnnxTrackingPolicy(const std::string& path);

    struct Out
    {
        std::vector<float> actions, joint_pos;
        std::array<float, 4> next_anchor_quat{}, anchor_quat{};
    };
    Out run(const std::vector<float>& obs_history, int frame);

    std::string meta(const std::string& key) const;
    std::vector<float> meta_vec(const std::string& key) const;
    bool has_meta(const std::string& key) const;

    int H = 0, O = 0, J = 0, num_frames = 0;
    float dt = 0.02f;
    std::vector<float> kp, kd, q0, action_scale, q_lo, q_hi;
    std::vector<std::string> joint_names;

private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "instanttrack"};
    Ort::SessionOptions opts_;
    std::unique_ptr<Ort::Session> session_;
    Ort::AllocatorWithDefaultOptions alloc_;
    std::vector<std::string> meta_keys_;
};

}  // namespace instanttrack

class State_InstantTrack : public FSMState
{
public:
    State_InstantTrack(int state_mode, std::string state_string);
    ~State_InstantTrack() { stop_thread(); }

    void enter() override;
    void run() override;
    void exit() override { stop_thread(); }

private:
    void loop();
    void stop_thread();
    void read_state(std::vector<float>& q, std::vector<float>& dq, float quat[4], float gyro[3]);

    std::unique_ptr<instanttrack::OnnxTrackingPolicy> policy_;
    std::string name_;
    int frame_start_ = 0, frame_end_ = 0;
    float prelude_s_ = 0.0f, hold_s_ = 0.5f, max_tilt_ = 1.3f, max_tilt_error_ = 0.8f;
    bool clip_targets_ = true, log_ = false;
    std::vector<float> stand_kp_, stand_kd_;

    std::thread thread_;
    std::atomic<bool> running_{false}, finished_{false}, fault_{false};
    std::mutex cmd_mtx_;
    std::vector<float> cmd_q_, cmd_kp_, cmd_kd_;  // read by run() at 1 kHz
    std::ofstream log_file_;
};

REGISTER_FSM(State_InstantTrack)
