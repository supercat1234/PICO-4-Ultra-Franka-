#include "franka_xr_teleop/loop_core.hpp"

#include <cstddef>

namespace franka_xr_teleop {

static_assert(std::atomic<double>::is_always_lock_free,
              "TargetMailbox requires lock-free atomic<double>");
static_assert(std::atomic<std::uint64_t>::is_always_lock_free,
              "TargetMailbox requires lock-free atomic<uint64_t>");

PoseMatrix identityPose() noexcept {
  PoseMatrix pose{};
  pose[0] = pose[5] = pose[10] = pose[15] = 1.0;
  return pose;
}

PoseMatrix fromRowMajor(const PoseMatrix& row_major) noexcept {
  PoseMatrix column_major{};
  for (std::size_t row = 0; row < 4; ++row) {
    for (std::size_t column = 0; column < 4; ++column) {
      column_major[column * 4 + row] = row_major[row * 4 + column];
    }
  }
  return column_major;
}

std::uint64_t TargetMailbox::publish(const PoseMatrix& pose,
                                     std::uint64_t heartbeat_ns) noexcept {
  epoch_.fetch_add(1, std::memory_order_acq_rel);
  for (std::size_t index = 0; index < pose.size(); ++index) {
    pose_[index].store(pose[index], std::memory_order_relaxed);
  }
  heartbeat_ns_.store(heartbeat_ns, std::memory_order_relaxed);
  active_.store(true, std::memory_order_relaxed);
  const auto sequence = sequence_.fetch_add(1, std::memory_order_relaxed) + 1;
  epoch_.fetch_add(1, std::memory_order_release);
  return sequence;
}

std::uint64_t TargetMailbox::publishHold() noexcept {
  epoch_.fetch_add(1, std::memory_order_acq_rel);
  active_.store(false, std::memory_order_relaxed);
  const auto sequence = sequence_.fetch_add(1, std::memory_order_relaxed) + 1;
  epoch_.fetch_add(1, std::memory_order_release);
  return sequence;
}

std::optional<TargetSnapshot> TargetMailbox::tryRead() const noexcept {
  for (int attempt = 0; attempt < 3; ++attempt) {
    const auto before = epoch_.load(std::memory_order_acquire);
    if ((before & 1U) != 0U) {
      continue;
    }
    TargetSnapshot snapshot;
    for (std::size_t index = 0; index < snapshot.pose.size(); ++index) {
      snapshot.pose[index] = pose_[index].load(std::memory_order_relaxed);
    }
    snapshot.heartbeat_ns = heartbeat_ns_.load(std::memory_order_relaxed);
    snapshot.sequence = sequence_.load(std::memory_order_relaxed);
    snapshot.active = active_.load(std::memory_order_relaxed);
    const auto after = epoch_.load(std::memory_order_acquire);
    if (before == after && (after & 1U) == 0U && snapshot.sequence != 0) {
      return snapshot;
    }
  }
  return std::nullopt;
}

LoopCore::LoopCore(std::chrono::nanoseconds watchdog_timeout) noexcept
    : watchdog_timeout_ns_(static_cast<std::uint64_t>(watchdog_timeout.count())) {}

void LoopCore::initialize(const PoseMatrix& pose) noexcept {
  target_ = pose;
  hold_pose_ = pose;
  active_ = false;
}

bool LoopCore::accept(const TargetSnapshot& target,
                      const PoseMatrix& current_commanded_pose) noexcept {
  if (target.sequence <= sequence_) {
    return false;
  }
  if (!target.active) {
    sequence_ = target.sequence;
    hold(current_commanded_pose);
    return true;
  }
  target_ = target.pose;
  heartbeat_ns_ = target.heartbeat_ns;
  sequence_ = target.sequence;
  active_ = true;
  return true;
}

void LoopCore::hold(const PoseMatrix& current_commanded_pose) noexcept {
  if (active_) {
    hold_pose_ = current_commanded_pose;
  }
  active_ = false;
}

bool LoopCore::watchdogExpired(std::uint64_t now_ns) const noexcept {
  return active_ && now_ns > heartbeat_ns_ &&
         now_ns - heartbeat_ns_ > watchdog_timeout_ns_;
}

bool LoopCore::active() const noexcept { return active_; }

const PoseMatrix& LoopCore::target() const noexcept { return target_; }

const PoseMatrix& LoopCore::desiredPose() const noexcept {
  return active_ ? target_ : hold_pose_;
}

}  // namespace franka_xr_teleop
