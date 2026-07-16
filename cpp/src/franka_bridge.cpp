#include "franka_xr_teleop/franka_bridge.hpp"

#include <franka/active_control_base.h>
#include <franka/control_types.h>
#include <franka/gripper.h>
#include <franka/rate_limiting.h>
#include <franka/robot.h>
#include <franka/robot_state.h>

#include <chrono>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <utility>

namespace franka_xr_teleop {
namespace {

std::uint64_t monotonicNanoseconds() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

franka::RealtimeConfig realtimeConfig(bool realtime) noexcept {
  return realtime ? franka::RealtimeConfig::kEnforce : franka::RealtimeConfig::kIgnore;
}

void fillStateSnapshot(StateSnapshot& snapshot,
                       const franka::RobotState& state,
                       bool watchdog_expired = false) noexcept {
  snapshot.pose = state.O_T_EE;
  snapshot.q = state.q;
  snapshot.dq = state.dq;
  snapshot.wrench = state.O_F_ext_hat_K;
  snapshot.timestamp_ns = state.time.toMSec() * 1'000'000ULL;
  snapshot.watchdog_expired = watchdog_expired;
}

}  // namespace

CartesianPoseJointImpedance::CartesianPoseJointImpedance(std::string hostname,
                                                         ControllerOptions options)
    : hostname_(std::move(hostname)), options_(options) {
  if (hostname_.empty()) {
    throw std::invalid_argument("hostname must not be empty");
  }
  if (options_.watchdog_ms == 0) {
    throw std::invalid_argument("watchdog_ms must be positive");
  }
  const std::array<double, 6> limits{options_.max_translation_velocity,
                                     options_.max_translation_acceleration,
                                     options_.max_translation_jerk,
                                     options_.max_rotation_velocity,
                                     options_.max_rotation_acceleration,
                                     options_.max_rotation_jerk};
  for (const double limit : limits) {
    if (!std::isfinite(limit) || limit <= 0.0) {
      throw std::invalid_argument("rate limits must be finite and positive");
    }
  }
}

CartesianPoseJointImpedance::~CartesianPoseJointImpedance() { requestStop(); }

void CartesianPoseJointImpedance::start() {
  bool expected = false;
  if (!started_.compare_exchange_strong(expected, true)) {
    return;
  }
  stop_requested_.store(false, std::memory_order_release);
  worker_ = std::thread(&CartesianPoseJointImpedance::run, this);
}

void CartesianPoseJointImpedance::setTarget(const PoseMatrix& pose,
                                            std::uint64_t heartbeat_ns) noexcept {
  mailbox_.publish(pose, heartbeat_ns);
}

void CartesianPoseJointImpedance::hold() noexcept { mailbox_.publishHold(); }

StateSnapshot CartesianPoseJointImpedance::getState() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return state_;
}

void CartesianPoseJointImpedance::requestStop() {
  stop_requested_.store(true, std::memory_order_release);
  if (worker_.joinable()) {
    worker_.join();
  }
}

void CartesianPoseJointImpedance::run() noexcept {
  try {
    franka::Robot robot(hostname_, realtimeConfig(options_.realtime));
    auto active = robot.startCartesianPoseControl(
        research_interface::robot::Move::ControllerMode::kJointImpedance);
    LoopCore core(std::chrono::milliseconds(options_.watchdog_ms));
    PoseMatrix last_applied = identityPose();
    bool initialized = false;
    bool watchdog_expired = false;

    while (true) {
      auto [robot_state, period] = active->readOnce();
      (void)period;
      if (!initialized) {
        last_applied = robot_state.O_T_EE_c;
        core.initialize(last_applied);
        initialized = true;
      }

      if (state_mutex_.try_lock()) {
        fillStateSnapshot(state_, robot_state, watchdog_expired);
        state_mutex_.unlock();
      }

      if (const auto command = mailbox_.tryRead(); command.has_value()) {
        if (core.accept(*command)) {
          watchdog_expired = false;
        }
      }

      const auto now_ns = monotonicNanoseconds();
      if (core.watchdogExpired(now_ns)) {
        core.hold();
        watchdog_expired = true;
      }

      PoseMatrix command = last_applied;
      if (core.active()) {
        command = franka::limitRate(
            options_.max_translation_velocity,
            options_.max_translation_acceleration,
            options_.max_translation_jerk,
            options_.max_rotation_velocity,
            options_.max_rotation_acceleration,
            options_.max_rotation_jerk,
            core.target(),
            robot_state.O_T_EE_c,
            robot_state.O_dP_EE_c,
            robot_state.O_ddP_EE_c);
      }

      if (stop_requested_.load(std::memory_order_acquire)) {
        active->writeOnce(franka::MotionFinished(franka::CartesianPose(last_applied)));
        break;
      }
      active->writeOnce(franka::CartesianPose(command));
      last_applied = command;
    }
  } catch (const std::exception& error) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    state_.worker_error = error.what();
  } catch (...) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    state_.worker_error = "unknown worker error";
  }
}

class FrankaGripper::Impl {
 public:
  explicit Impl(const std::string& hostname) : gripper(hostname) {}
  franka::Gripper gripper;
};

FrankaGripper::FrankaGripper(const std::string& hostname)
    : impl_(std::make_unique<Impl>(hostname)) {}
FrankaGripper::~FrankaGripper() = default;
FrankaGripper::FrankaGripper(FrankaGripper&&) noexcept = default;
FrankaGripper& FrankaGripper::operator=(FrankaGripper&&) noexcept = default;

bool FrankaGripper::homing() const { return impl_->gripper.homing(); }

bool FrankaGripper::grasp(double width,
                          double speed,
                          double force,
                          double epsilon_inner,
                          double epsilon_outer) const {
  return impl_->gripper.grasp(width, speed, force, epsilon_inner, epsilon_outer);
}

bool FrankaGripper::move(double width, double speed) const {
  return impl_->gripper.move(width, speed);
}

bool FrankaGripper::stop() const { return impl_->gripper.stop(); }

GripperSnapshot FrankaGripper::readOnce() const {
  const auto state = impl_->gripper.readOnce();
  return GripperSnapshot{state.width,
                         state.max_width,
                         state.is_grasped,
                         state.temperature,
                         state.time.toMSec() * 1'000'000ULL};
}

StateSnapshot readRobotStateOnce(const std::string& hostname, bool realtime) {
  franka::Robot robot(hostname, realtimeConfig(realtime));
  StateSnapshot snapshot;
  fillStateSnapshot(snapshot, robot.readOnce());
  return snapshot;
}

}  // namespace franka_xr_teleop
