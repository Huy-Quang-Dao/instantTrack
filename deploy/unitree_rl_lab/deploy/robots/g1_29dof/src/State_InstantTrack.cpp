// Part of InstantTrack (MIT License). See include/State_InstantTrack.h.
#include "State_InstantTrack.h"

#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <sstream>

#include "InstantTrackObs.h"

namespace instanttrack
{

static std::vector<float> split_floats(const std::string& s)
{
    std::vector<float> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) v.push_back(std::stof(item));
    return v;
}

static std::vector<std::string> split_strings(const std::string& s)
{
    std::vector<std::string> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) v.push_back(item);
    return v;
}

OnnxTrackingPolicy::OnnxTrackingPolicy(const std::string& path)
{
    opts_.SetIntraOpNumThreads(1);
    opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    session_ = std::make_unique<Ort::Session>(env_, path.c_str(), opts_);
    auto md = session_->GetModelMetadata();
    for (auto& k : md.GetCustomMetadataMapKeysAllocated(alloc_)) meta_keys_.emplace_back(k.get());

    auto shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();  // (1, H, O)
    if (shape.size() != 3) throw std::runtime_error("obs_history must be (1, H, O)");
    H = static_cast<int>(shape[1]);
    O = static_cast<int>(shape[2]);
    joint_names = split_strings(meta("joint_names"));
    J = static_cast<int>(joint_names.size());
    if (O != 3 * J + 12) throw std::runtime_error("observation size != 3 J + 12");
    if (std::stoi(meta("observation_history")) != H) throw std::runtime_error("observation_history mismatch");
    num_frames = std::stoi(meta("motion_num_frames"));
    dt = std::stof(meta("control_dt"));
    kp = meta_vec("joint_stiffness");
    kd = meta_vec("joint_damping");
    q0 = meta_vec("default_joint_pos");
    action_scale = meta_vec("action_scale");
    if (has_meta("joint_pos_lower")) {
        q_lo = meta_vec("joint_pos_lower");
        q_hi = meta_vec("joint_pos_upper");
    }
}

bool OnnxTrackingPolicy::has_meta(const std::string& key) const
{
    return std::find(meta_keys_.begin(), meta_keys_.end(), key) != meta_keys_.end();
}

std::string OnnxTrackingPolicy::meta(const std::string& key) const
{
    if (!has_meta(key)) throw std::runtime_error("ONNX metadata has no '" + key + "'");
    Ort::AllocatorWithDefaultOptions a;
    auto md = session_->GetModelMetadata();
    return std::string(md.LookupCustomMetadataMapAllocated(key.c_str(), a).get());
}

std::vector<float> OnnxTrackingPolicy::meta_vec(const std::string& key) const { return split_floats(meta(key)); }

OnnxTrackingPolicy::Out OnnxTrackingPolicy::run(const std::vector<float>& obs_history, int frame)
{
    auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    std::array<int64_t, 3> s_obs{1, H, O};
    std::array<int64_t, 2> s_t{1, 1};
    float t = static_cast<float>(frame);
    std::array<Ort::Value, 2> in{
        Ort::Value::CreateTensor<float>(mem, const_cast<float*>(obs_history.data()), obs_history.size(), s_obs.data(), 3),
        Ort::Value::CreateTensor<float>(mem, &t, 1, s_t.data(), 2)};
    const char* in_names[] = {"obs_history", "time_step"};
    const char* out_names[] = {"actions", "joint_pos", "body_quat_w", "next_anchor_quat_w"};
    auto out = session_->Run(Ort::RunOptions{nullptr}, in_names, in.data(), 2, out_names, 4);
    Out r;
    const float* a = out[0].GetTensorData<float>();
    r.actions.assign(a, a + J);
    const float* jp = out[1].GetTensorData<float>();
    r.joint_pos.assign(jp, jp + J);
    const float* bq = out[2].GetTensorData<float>();  // (1, B, 4): body 0 = pelvis
    for (int i = 0; i < 4; ++i) r.anchor_quat[i] = bq[i];
    const float* nq = out[3].GetTensorData<float>();
    for (int i = 0; i < 4; ++i) r.next_anchor_quat[i] = nq[i];
    return r;
}

}  // namespace instanttrack

State_InstantTrack::State_InstantTrack(int state_mode, std::string state_string)
    : FSMState(state_mode, state_string), name_(state_string)
{
    auto cfg = param::config["FSM"][state_string];
    std::filesystem::path p = cfg["policy"].as<std::string>();
    if (!p.is_absolute()) p = param::proj_dir / p;
    policy_ = std::make_unique<instanttrack::OnnxTrackingPolicy>(p.string());
    if (policy_->J != static_cast<int>(lowcmd->msg_.motor_cmd().size()) && policy_->J != 29)
        throw std::runtime_error("policy joint count does not match the robot");

    const float dt = policy_->dt;
    const float t0 = cfg["time_start"] ? cfg["time_start"].as<float>() : 0.0f;
    frame_start_ = std::clamp(static_cast<int>(std::lround(t0 / dt)), 0, policy_->num_frames - 1);
    frame_end_ = policy_->num_frames - 1;
    if (cfg["time_end"])
        frame_end_ = std::clamp(static_cast<int>(std::lround(cfg["time_end"].as<float>() / dt)), frame_start_, policy_->num_frames - 1);
    if (cfg["prelude_s"]) prelude_s_ = cfg["prelude_s"].as<float>();
    if (cfg["hold_s"]) hold_s_ = cfg["hold_s"].as<float>();
    if (cfg["max_tilt"]) max_tilt_ = cfg["max_tilt"].as<float>();
    if (cfg["max_tilt_error"]) max_tilt_error_ = cfg["max_tilt_error"].as<float>();
    if (cfg["clip_targets"]) clip_targets_ = cfg["clip_targets"].as<bool>();
    if (cfg["log"]) log_ = cfg["log"].as<bool>();
    stand_kp_ = param::config["FSM"]["FixStand"]["kp"].as<std::vector<float>>();
    stand_kd_ = param::config["FSM"]["FixStand"]["kd"].as<std::vector<float>>();
    spdlog::info("{}: policy {} ({}), frames {}..{} of {}, history {}", name_, p.filename().string(),
                 policy_->meta("motion"), frame_start_, frame_end_, policy_->num_frames, policy_->H);

    const std::string finish = cfg["on_finish"] ? cfg["on_finish"].as<std::string>() : "Velocity";
    registered_checks.emplace_back(std::make_pair([this]() -> bool { return fault_.load(); }, FSMStringMap.right.at("Passive")));
    registered_checks.emplace_back(std::make_pair([this]() -> bool { return finished_.load(); }, FSMStringMap.right.at(finish)));
}

void State_InstantTrack::read_state(std::vector<float>& q, std::vector<float>& dq, float quat[4], float gyro[3])
{
    std::lock_guard<std::mutex> lock(lowstate->mutex_);
    const auto& m = lowstate->msg_;
    for (int i = 0; i < policy_->J; ++i) {
        q[i] = m.motor_state()[i].q();
        dq[i] = m.motor_state()[i].dq();
    }
    for (int i = 0; i < 4; ++i) quat[i] = m.imu_state().quaternion()[i];
    for (int i = 0; i < 3; ++i) gyro[i] = m.imu_state().gyroscope()[i];
}

void State_InstantTrack::enter()
{
    const int J = policy_->J;
    std::vector<float> q(J), dq(J);
    float quat[4], gyro[3];
    read_state(q, dq, quat, gyro);
    {
        std::lock_guard<std::mutex> lock(cmd_mtx_);
        cmd_q_.assign(J, 0.0f);
        for (int i = 0; i < J; ++i) cmd_q_[i] = lowcmd->msg_.motor_cmd()[i].q();  // continue from the last command
        cmd_kp_ = stand_kp_;
        cmd_kd_ = stand_kd_;
    }
    finished_ = false;
    fault_ = false;
    if (log_) {
        std::filesystem::create_directories(param::proj_dir / "log");
        auto now = std::time(nullptr);
        char buf[32];
        std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", std::localtime(&now));
        log_file_.open((param::proj_dir / "log" / (name_ + "_" + buf + ".csv")).string());
    }
    running_ = true;
    thread_ = std::thread([this] { loop(); });
}

void State_InstantTrack::stop_thread()
{
    running_ = false;
    if (thread_.joinable()) thread_.join();
    if (log_file_.is_open()) log_file_.close();
}

void State_InstantTrack::run()
{
    std::lock_guard<std::mutex> lock(cmd_mtx_);
    for (int i = 0; i < policy_->J; ++i) {
        auto& m = lowcmd->msg_.motor_cmd()[i];
        m.q() = cmd_q_[i];
        m.dq() = 0.0f;
        m.tau() = 0.0f;
        m.kp() = cmd_kp_[i];
        m.kd() = cmd_kd_[i];
    }
}

void State_InstantTrack::loop()
{
    using clock = std::chrono::steady_clock;
    auto& P = *policy_;
    const int J = P.J;
    const auto dt = std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(P.dt));
    std::vector<float> q(J), dq(J), a_prev(J, 0.0f), hist;
    float quat[4], gyro[3];

    // prelude (prelude_s > 0): last command -> reference pose of the start frame (FixStand gains), then hold
    std::vector<float> q_start;
    {
        std::lock_guard<std::mutex> lock(cmd_mtx_);
        q_start = cmd_q_;
    }
    const auto ref0 = P.run(std::vector<float>(P.H * P.O, 0.0f), frame_start_);
    const int n_pre = static_cast<int>(std::lround(prelude_s_ / P.dt));  // 0: the policy starts from the current pose
    const int n_hold = n_pre > 0 ? static_cast<int>(std::lround(hold_s_ / P.dt)) : 0;
    auto wake = clock::now();
    for (int k = 0; k < n_pre + n_hold && running_; ++k) {
        const float s = std::min(1.0f, static_cast<float>(k + 1) / n_pre);
        {
            std::lock_guard<std::mutex> lock(cmd_mtx_);
            for (int i = 0; i < J; ++i) cmd_q_[i] = (1 - s) * q_start[i] + s * ref0.joint_pos[i];
        }
        wake += dt;
        std::this_thread::sleep_until(wake);
    }
    if (!running_) return;

    // policy: heading alignment, then 50 Hz
    read_state(q, dq, quat, gyro);
    Eigen::Quaternionf q_robot(quat[0], quat[1], quat[2], quat[3]);
    Eigen::Quaternionf q_ref0(ref0.anchor_quat[0], ref0.anchor_quat[1], ref0.anchor_quat[2], ref0.anchor_quat[3]);
    const float align = instanttrack::yaw_of(q_robot) - instanttrack::yaw_of(q_ref0);
    std::array<float, 4> ref_quat = ref0.anchor_quat;
    {
        std::lock_guard<std::mutex> lock(cmd_mtx_);
        cmd_kp_ = P.kp;
        cmd_kd_ = P.kd;
    }
    spdlog::info("{}: policy takes over (heading alignment {:.1f} deg)", name_, align * 57.2958f);

    int f = frame_start_;
    wake = clock::now();
    while (running_) {
        read_state(q, dq, quat, gyro);
        // fall detection, as the training evaluator terminates: the pelvis z axis's vertical component differs from
        // the reference's by more than max_tilt_error (motions that bend over stay allowed), or the pelvis tilts more
        // than max_tilt from vertical whatever the reference does
        const Eigen::Matrix3f R = Eigen::Quaternionf(quat[0], quat[1], quat[2], quat[3]).normalized().toRotationMatrix();
        const Eigen::Matrix3f Rr = Eigen::Quaternionf(ref_quat[0], ref_quat[1], ref_quat[2], ref_quat[3]).normalized().toRotationMatrix();
        const float tilt = std::acos(std::clamp(R(2, 2), -1.0f, 1.0f));
        if (std::fabs(R(2, 2) - Rr(2, 2)) > max_tilt_error_ || tilt > max_tilt_) {
            spdlog::warn("{}: fall detected (tilt {:.0f} deg, reference {:.0f} deg) -> Passive", name_, tilt * 57.2958f,
                         std::acos(std::clamp(Rr(2, 2), -1.0f, 1.0f)) * 57.2958f);
            fault_ = true;
            break;
        }
        auto o = instanttrack::build_obs(q, dq, P.q0, quat, gyro, a_prev, ref_quat.data(), align);
        if (hist.empty()) {
            for (int h = 0; h < P.H; ++h) hist.insert(hist.end(), o.begin(), o.end());
        } else {
            std::move(hist.begin() + P.O, hist.end(), hist.begin());
            std::copy(o.begin(), o.end(), hist.end() - P.O);
        }
        const auto t_inf = clock::now();
        auto out = P.run(hist, f);
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t_inf).count();
        if (ms > 10.0) spdlog::warn("{}: inference took {:.1f} ms", name_, ms);

        std::vector<float> tgt(J);
        bool finite = true;
        for (int i = 0; i < J; ++i) {
            finite = finite && std::isfinite(out.actions[i]);
            tgt[i] = P.q0[i] + P.action_scale[i] * out.actions[i];
            if (clip_targets_ && !P.q_lo.empty()) tgt[i] = std::clamp(tgt[i], P.q_lo[i], P.q_hi[i]);
        }
        if (!finite) {
            spdlog::error("{}: non-finite action -> Passive", name_);
            fault_ = true;
            break;
        }
        {
            std::lock_guard<std::mutex> lock(cmd_mtx_);
            cmd_q_ = tgt;
        }
        if (log_file_.is_open()) {
            log_file_ << f << ',' << ms;
            for (float x : o) log_file_ << ',' << x;
            for (float x : out.actions) log_file_ << ',' << x;
            log_file_ << '\n';
        }
        a_prev = out.actions;
        ref_quat = out.next_anchor_quat;
        if (f >= frame_end_) {
            spdlog::info("{}: motion finished", name_);
            finished_ = true;
            break;
        }
        ++f;
        wake += dt;
        if (clock::now() > wake + dt) {
            spdlog::warn("{}: control loop overran by {:.1f} ms", name_,
                         std::chrono::duration<double, std::milli>(clock::now() - wake).count());
            wake = clock::now();
        }
        std::this_thread::sleep_until(wake);
    }
}
