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
};

struct StateSnapshot {
  PoseMatrix pose{identityPose()};
  std::array<double, 7> q{};
  std::array<double, 7> dq{};
  std::array<double, 6> wrench{};
  std::uint64_t timestamp_ns{0};
  bool watchdog_expired{false};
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
