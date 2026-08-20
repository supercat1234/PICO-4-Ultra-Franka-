#pragma once

#include "franka_xr_teleop/loop_core.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace franka_xr_teleop {

struct ControllerOptions {
  std::uint64_t watchdog_ms{100};
  bool realtime{true};
  double max_translation_velocity{0.05};
  double max_translation_acceleration{0.2};
  double max_translation_jerk{1.0};
  double max_rotation_velocity{0.3};
  double max_rotation_acceleration{1.0};
  double max_rotation_jerk{5.0};
  double trajectory_natural_frequency{2.0};
  double cartesian_filter_cutoff_hz{10.0};
};

struct CartesianGeneratorState {
  PoseMatrix pose{identityPose()};
  std::array<double, 6> twist{};
  std::array<double, 6> acceleration{};
};

CartesianGeneratorState advanceCartesianPose(
    const ControllerOptions& options,
    const PoseMatrix& target_pose,
    const CartesianGeneratorState& previous,
    double dt_sec);

class CartesianPoseGenerator {
 public:
  explicit CartesianPoseGenerator(ControllerOptions options);

  void initialize(const PoseMatrix& pose,
                  const std::array<double, 6>& twist,
                  const std::array<double, 6>& acceleration) noexcept;
  const CartesianGeneratorState& advance(const PoseMatrix& target_pose,
                                         double dt_sec);
  void beginStop();
  const CartesianGeneratorState& advanceStop(double dt_sec);
  bool stopping() const noexcept;
  void hold(const PoseMatrix& applied_pose) noexcept;
  const CartesianGeneratorState& state() const noexcept;

 private:
  ControllerOptions options_;
  CartesianGeneratorState state_;
  PoseMatrix stop_pose_{identityPose()};
  bool initialized_{false};
  bool stopping_{false};
};

bool holdTwistExceeded(const std::array<double, 6>& commanded_twist) noexcept;

struct StateSnapshot {
  PoseMatrix pose{identityPose()};
  PoseMatrix desired_pose{identityPose()};
  PoseMatrix commanded_pose{identityPose()};
  PoseMatrix generator_pose{identityPose()};
  std::array<double, 6> desired_velocity{};
  std::array<double, 6> commanded_velocity{};
  std::array<double, 6> commanded_acceleration{};
  std::array<double, 7> q{};
  std::array<double, 7> dq{};
  std::array<double, 6> wrench{};
  std::uint64_t timestamp_ns{0};
  double control_command_success_rate{0.0};
  double dt_sec{0.0};
  bool watchdog_expired{false};
  bool controller_active{false};
  std::string worker_error;
};

struct GripperSnapshot {
  double width{0.0};
  double max_width{0.0};
  bool is_grasped{false};
  std::uint16_t temperature{0};
  std::uint64_t timestamp_ns{0};
};

class CartesianPoseJointImpedance {
 public:
  CartesianPoseJointImpedance(std::string hostname, ControllerOptions options);
  ~CartesianPoseJointImpedance();

  CartesianPoseJointImpedance(const CartesianPoseJointImpedance&) = delete;
  CartesianPoseJointImpedance& operator=(const CartesianPoseJointImpedance&) = delete;

  void start();
  void setTarget(const PoseMatrix& pose, std::uint64_t heartbeat_ns) noexcept;
  void hold() noexcept;
  StateSnapshot getState() const;
  void requestStop();

 private:
  void run() noexcept;

  std::string hostname_;
  ControllerOptions options_;
  TargetMailbox mailbox_;
  std::atomic<bool> started_{false};
  std::atomic<bool> stop_requested_{false};
  mutable std::mutex state_mutex_;
  StateSnapshot state_;
  std::thread worker_;
};

class FrankaGripper {
 public:
  explicit FrankaGripper(const std::string& hostname);
  ~FrankaGripper();
  FrankaGripper(FrankaGripper&&) noexcept;
  FrankaGripper& operator=(FrankaGripper&&) noexcept;

  bool homing() const;
  bool grasp(double width,
             double speed,
             double force,
             double epsilon_inner,
             double epsilon_outer) const;
  bool move(double width, double speed) const;
  bool stop() const;
  GripperSnapshot readOnce() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

StateSnapshot readRobotStateOnce(const std::string& hostname, bool realtime);

}  // namespace franka_xr_teleop
