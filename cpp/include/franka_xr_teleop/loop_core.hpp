#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>

namespace franka_xr_teleop {

using PoseMatrix = std::array<double, 16>;

PoseMatrix identityPose() noexcept;
PoseMatrix fromRowMajor(const PoseMatrix& row_major) noexcept;

struct TargetSnapshot {
  PoseMatrix pose{};
  std::uint64_t heartbeat_ns{0};
  std::uint64_t sequence{0};
  bool active{true};
};

class TargetMailbox {
 public:
  std::uint64_t publish(const PoseMatrix& pose, std::uint64_t heartbeat_ns) noexcept;
  std::uint64_t publishHold() noexcept;
  std::optional<TargetSnapshot> tryRead() const noexcept;

 private:
  mutable std::atomic<std::uint64_t> epoch_{0};
  std::array<std::atomic<double>, 16> pose_{};
  std::atomic<std::uint64_t> heartbeat_ns_{0};
  std::atomic<std::uint64_t> sequence_{0};
  std::atomic<bool> active_{false};
};

class LoopCore {
 public:
  explicit LoopCore(std::chrono::nanoseconds watchdog_timeout) noexcept;

  void initialize(const PoseMatrix& pose) noexcept;
  bool accept(const TargetSnapshot& target,
              const PoseMatrix& current_commanded_pose) noexcept;
  void hold(const PoseMatrix& current_commanded_pose) noexcept;
  bool watchdogExpired(std::uint64_t now_ns) const noexcept;
  bool active() const noexcept;
  const PoseMatrix& target() const noexcept;
  const PoseMatrix& desiredPose() const noexcept;

 private:
  std::uint64_t watchdog_timeout_ns_;
  std::uint64_t heartbeat_ns_{0};
  std::uint64_t sequence_{0};
  PoseMatrix target_{identityPose()};
  PoseMatrix hold_pose_{identityPose()};
  bool active_{false};
};

}  // namespace franka_xr_teleop
