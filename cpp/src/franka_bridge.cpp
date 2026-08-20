#include "franka_xr_teleop/franka_bridge.hpp"

#include <eigen3/Eigen/Geometry>

#include <franka/control_types.h>
#include <franka/gripper.h>
#include <franka/lowpass_filter.h>
#include <franka/robot.h>
#include <franka/robot_state.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <utility>

namespace franka_xr_teleop {
namespace {

constexpr double kHoldTranslationVelocityThreshold = 0.001;
constexpr double kHoldRotationVelocityThreshold = 0.01;
constexpr double kGeneratorTranslationStopVelocity = 0.0001;
constexpr double kGeneratorRotationStopVelocity = 0.001;
constexpr double kGeneratorTranslationStopAcceleration = 0.001;
constexpr double kGeneratorRotationStopAcceleration = 0.01;
constexpr double kStoppingTimeoutSeconds = 10.0;
constexpr double kFinishTranslationVelocity = 0.0001;
constexpr double kFinishRotationVelocity = 0.001;
constexpr double kFinishTranslationAcceleration = 0.005;
constexpr double kFinishRotationAcceleration = 0.05;
constexpr double kFinishJointVelocity = 0.001;
constexpr double kFinishJointAcceleration = 0.05;
constexpr std::size_t kFinishStableCycles = 100;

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
                       const PoseMatrix& generator_pose,
                       double dt_sec = 0.0,
                       bool watchdog_expired = false,
                       bool controller_active = false) noexcept {
  snapshot.pose = state.O_T_EE;
  snapshot.desired_pose = state.O_T_EE_d;
  snapshot.commanded_pose = state.O_T_EE_c;
  snapshot.generator_pose = generator_pose;
  snapshot.desired_velocity = state.O_dP_EE_d;
  snapshot.commanded_velocity = state.O_dP_EE_c;
  snapshot.commanded_acceleration = state.O_ddP_EE_c;
  snapshot.q = state.q;
  snapshot.dq = state.dq;
  snapshot.wrench = state.O_F_ext_hat_K;
  snapshot.timestamp_ns = state.time.toMSec() * 1'000'000ULL;
  snapshot.control_command_success_rate = state.control_command_success_rate;
  snapshot.dt_sec = dt_sec;
  snapshot.watchdog_expired = watchdog_expired;
  snapshot.controller_active = controller_active;
}

Eigen::Vector3d clampNorm(const Eigen::Vector3d& value, double maximum) {
  const double norm = value.norm();
  if (norm <= maximum || norm == 0.0) {
    return value;
  }
  return value * (maximum / norm);
}

struct VectorStep {
  Eigen::Vector3d velocity;
  Eigen::Vector3d acceleration;
};

VectorStep advanceVector(const Eigen::Vector3d& error,
                         const Eigen::Vector3d& previous_velocity,
                         const Eigen::Vector3d& previous_acceleration,
                         double max_velocity,
                         double max_acceleration,
                         double max_jerk,
                         double natural_frequency,
                         double dt_sec) {
  const Eigen::Vector3d desired_acceleration =
      natural_frequency * natural_frequency * error -
      2.0 * natural_frequency * previous_velocity;
  const Eigen::Vector3d acceleration_delta =
      clampNorm(desired_acceleration - previous_acceleration,
                max_jerk * dt_sec);
  const Eigen::Vector3d next_acceleration =
      clampNorm(previous_acceleration + acceleration_delta, max_acceleration);
  const Eigen::Vector3d next_velocity =
      clampNorm(previous_velocity + next_acceleration * dt_sec, max_velocity);
  return VectorStep{next_velocity, next_acceleration};
}

double maxAbs(const std::array<double, 7>& values) noexcept {
  double maximum = 0.0;
  for (const double value : values) {
    maximum = std::max(maximum, std::abs(value));
  }
  return maximum;
}

bool commandMotionSettled(const franka::RobotState& state) noexcept {
  const Eigen::Map<const Eigen::Vector3d> linear_velocity(
      state.O_dP_EE_c.data());
  const Eigen::Map<const Eigen::Vector3d> angular_velocity(
      state.O_dP_EE_c.data() + 3);
  const Eigen::Map<const Eigen::Vector3d> linear_acceleration(
      state.O_ddP_EE_c.data());
  const Eigen::Map<const Eigen::Vector3d> angular_acceleration(
      state.O_ddP_EE_c.data() + 3);
  return linear_velocity.norm() <= kFinishTranslationVelocity &&
         angular_velocity.norm() <= kFinishRotationVelocity &&
         linear_acceleration.norm() <= kFinishTranslationAcceleration &&
         angular_acceleration.norm() <= kFinishRotationAcceleration &&
         maxAbs(state.dq_d) <= kFinishJointVelocity &&
         maxAbs(state.ddq_d) <= kFinishJointAcceleration;
}

}  // namespace

CartesianGeneratorState advanceCartesianPose(
    const ControllerOptions& options,
    const PoseMatrix& target_pose,
    const CartesianGeneratorState& previous,
    double dt_sec) {
  if (!std::isfinite(dt_sec) || dt_sec <= 0.0) {
    throw std::invalid_argument("dt_sec must be finite and positive");
  }
  const Eigen::Affine3d target(Eigen::Matrix4d::Map(target_pose.data()));
  const Eigen::Affine3d previous_pose(
      Eigen::Matrix4d::Map(previous.pose.data()));
  Eigen::Affine3d next_pose = previous_pose;
  const Eigen::Map<const Eigen::Vector3d> previous_linear_velocity(
      previous.twist.data());
  const Eigen::Map<const Eigen::Vector3d> previous_angular_velocity(
      previous.twist.data() + 3);
  const Eigen::Map<const Eigen::Vector3d> previous_linear_acceleration(
      previous.acceleration.data());
  const Eigen::Map<const Eigen::Vector3d> previous_angular_acceleration(
      previous.acceleration.data() + 3);

  const Eigen::Vector3d translation_delta =
      target.translation() - previous_pose.translation();
  const VectorStep translation = advanceVector(
      translation_delta,
      previous_linear_velocity,
      previous_linear_acceleration,
      options.max_translation_velocity,
      options.max_translation_acceleration,
      options.max_translation_jerk,
      options.trajectory_natural_frequency,
      dt_sec);
  next_pose.translation() += translation.velocity * dt_sec;

  const Eigen::AngleAxisd rotation_delta(
      target.rotation() * previous_pose.rotation().transpose());
  const VectorStep rotation = advanceVector(
      rotation_delta.axis() * rotation_delta.angle(),
      previous_angular_velocity,
      previous_angular_acceleration,
      options.max_rotation_velocity,
      options.max_rotation_acceleration,
      options.max_rotation_jerk,
      options.trajectory_natural_frequency,
      dt_sec);
  const double rotation_step = rotation.velocity.norm() * dt_sec;
  if (rotation_step > 0.0) {
    next_pose.linear() =
        Eigen::AngleAxisd(rotation_step, rotation.velocity.normalized())
            .toRotationMatrix() *
        previous_pose.rotation();
  }

  CartesianGeneratorState result;
  Eigen::Map<Eigen::Matrix4d>(result.pose.data()) = next_pose.matrix();
  Eigen::Map<Eigen::Vector3d>(result.twist.data()) = translation.velocity;
  Eigen::Map<Eigen::Vector3d>(result.twist.data() + 3) = rotation.velocity;
  Eigen::Map<Eigen::Vector3d>(result.acceleration.data()) =
      translation.acceleration;
  Eigen::Map<Eigen::Vector3d>(result.acceleration.data() + 3) =
      rotation.acceleration;
  return result;
}

CartesianPoseGenerator::CartesianPoseGenerator(ControllerOptions options)
    : options_(std::move(options)) {}

void CartesianPoseGenerator::initialize(
    const PoseMatrix& pose,
    const std::array<double, 6>& twist,
    const std::array<double, 6>& acceleration) noexcept {
  state_.pose = pose;
  state_.twist = twist;
  state_.acceleration = acceleration;
  initialized_ = true;
}

const CartesianGeneratorState& CartesianPoseGenerator::advance(
    const PoseMatrix& target_pose,
    double dt_sec) {
  if (!initialized_) {
    throw std::logic_error("CartesianPoseGenerator must be initialized");
  }
  state_ = advanceCartesianPose(options_, target_pose, state_, dt_sec);
  return state_;
}

void CartesianPoseGenerator::beginStop() {
  if (!initialized_) {
    throw std::logic_error("CartesianPoseGenerator must be initialized");
  }
  if (stopping_) {
    return;
  }
  Eigen::Affine3d stop(Eigen::Matrix4d::Map(state_.pose.data()));
  const Eigen::Map<const Eigen::Vector3d> linear_velocity(state_.twist.data());
  const Eigen::Map<const Eigen::Vector3d> angular_velocity(
      state_.twist.data() + 3);
  stop.translation() +=
      linear_velocity / options_.trajectory_natural_frequency;
  const double angular_speed = angular_velocity.norm();
  if (angular_speed > 0.0) {
    stop.linear() =
        Eigen::AngleAxisd(angular_speed / options_.trajectory_natural_frequency,
                          angular_velocity.normalized())
            .toRotationMatrix() *
        stop.rotation();
  }
  Eigen::Map<Eigen::Matrix4d>(stop_pose_.data()) = stop.matrix();
  stopping_ = true;
}

const CartesianGeneratorState& CartesianPoseGenerator::advanceStop(
    double dt_sec) {
  if (!stopping_) {
    return state_;
  }
  state_ = advanceCartesianPose(options_, stop_pose_, state_, dt_sec);
  const Eigen::Map<const Eigen::Vector3d> linear_velocity(state_.twist.data());
  const Eigen::Map<const Eigen::Vector3d> angular_velocity(
      state_.twist.data() + 3);
  const Eigen::Map<const Eigen::Vector3d> linear_acceleration(
      state_.acceleration.data());
  const Eigen::Map<const Eigen::Vector3d> angular_acceleration(
      state_.acceleration.data() + 3);
  if (linear_velocity.norm() <= kGeneratorTranslationStopVelocity &&
      angular_velocity.norm() <= kGeneratorRotationStopVelocity &&
      linear_acceleration.norm() <= kGeneratorTranslationStopAcceleration &&
      angular_acceleration.norm() <= kGeneratorRotationStopAcceleration) {
    // Keep the pose from this cycle. Snapping to stop_pose_ would introduce a
    // final position step even though the internal velocity is nearly zero.
    state_.twist = {};
    state_.acceleration = {};
    stopping_ = false;
  }
  return state_;
}

bool CartesianPoseGenerator::stopping() const noexcept { return stopping_; }

void CartesianPoseGenerator::hold(const PoseMatrix& applied_pose) noexcept {
  state_.pose = applied_pose;
  state_.twist = {};
  state_.acceleration = {};
  stopping_ = false;
}

const CartesianGeneratorState& CartesianPoseGenerator::state() const noexcept {
  return state_;
}

bool holdTwistExceeded(
    const std::array<double, 6>& commanded_twist) noexcept {
  const Eigen::Map<const Eigen::Vector3d> translation(commanded_twist.data());
  const Eigen::Map<const Eigen::Vector3d> rotation(commanded_twist.data() + 3);
  return translation.norm() > kHoldTranslationVelocityThreshold ||
         rotation.norm() > kHoldRotationVelocityThreshold;
}

CartesianPoseJointImpedance::CartesianPoseJointImpedance(std::string hostname,
                                                         ControllerOptions options)
    : hostname_(std::move(hostname)), options_(options) {
  if (hostname_.empty()) {
    throw std::invalid_argument("hostname must not be empty");
  }
  if (options_.watchdog_ms == 0) {
    throw std::invalid_argument("watchdog_ms must be positive");
  }
  const std::array<double, 8> limits{options_.max_translation_velocity,
                                     options_.max_translation_acceleration,
                                     options_.max_translation_jerk,
                                     options_.max_rotation_velocity,
                                     options_.max_rotation_acceleration,
                                     options_.max_rotation_jerk,
                                     options_.trajectory_natural_frequency,
                                     options_.cartesian_filter_cutoff_hz};
  for (const double limit : limits) {
    if (!std::isfinite(limit) || limit <= 0.0) {
      throw std::invalid_argument("rate limits must be finite and positive");
    }
  }
  if (options_.cartesian_filter_cutoff_hz > franka::kMaxCutoffFrequency) {
    throw std::invalid_argument("cartesian filter cutoff exceeds libfranka maximum");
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
    robot.setCollisionBehavior(
        {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
        {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
        {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}},
        {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}});
    LoopCore core(std::chrono::milliseconds(options_.watchdog_ms));
    PoseMatrix last_applied = identityPose();
    CartesianPoseGenerator generator(options_);
    bool initialized = false;
    bool watchdog_expired = false;
    double stopping_elapsed_sec = 0.0;
    std::size_t finish_stable_cycles = 0;

    robot.control(
        [&](const franka::RobotState& robot_state,
            franka::Duration period) -> franka::CartesianPose {
      const double dt_sec = period.toSec();
      if (!initialized) {
        last_applied = robot_state.O_T_EE_c;
        generator.initialize(last_applied,
                             robot_state.O_dP_EE_c,
                             robot_state.O_ddP_EE_c);
        core.initialize(last_applied);
        initialized = true;
      }

      bool entered_hold = false;
      if (const auto command = mailbox_.tryRead(); command.has_value()) {
        if (!(generator.stopping() && command->active)) {
          const bool was_active = core.active();
          if (core.accept(*command, last_applied)) {
            watchdog_expired = false;
            entered_hold = was_active && !core.active();
          }
        }
      }

      const auto now_ns = monotonicNanoseconds();
      if (core.watchdogExpired(now_ns)) {
        core.hold(last_applied);
        entered_hold = true;
        watchdog_expired = true;
      }

      const bool stop_requested =
          stop_requested_.load(std::memory_order_acquire);
      if (stop_requested && core.active()) {
        core.hold(last_applied);
        entered_hold = true;
      }

      if (entered_hold) {
        generator.beginStop();
        stopping_elapsed_sec = 0.0;
      }

      if (dt_sec > 0.0 && generator.stopping()) {
        generator.advanceStop(dt_sec);
        stopping_elapsed_sec += dt_sec;
        if (stopping_elapsed_sec > kStoppingTimeoutSeconds) {
          throw std::runtime_error(
              "controlled stop did not converge within 10 seconds");
        }
      } else if (dt_sec > 0.0 && core.active()) {
        generator.advance(core.desiredPose(), dt_sec);
      }

      last_applied = generator.state().pose;

      if (state_mutex_.try_lock()) {
        fillStateSnapshot(
            state_, robot_state, generator.state().pose, dt_sec, watchdog_expired,
            core.active());
        state_mutex_.unlock();
      }

      if (stop_requested && !generator.stopping() &&
          commandMotionSettled(robot_state)) {
        ++finish_stable_cycles;
      } else {
        finish_stable_cycles = 0;
      }
      if (finish_stable_cycles >= kFinishStableCycles) {
        return franka::MotionFinished(franka::CartesianPose(last_applied));
      }
      return franka::CartesianPose(last_applied);
        },
        franka::ControllerMode::kJointImpedance,
        true,
        options_.cartesian_filter_cutoff_hz);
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
  const auto state = robot.readOnce();
  fillStateSnapshot(snapshot, state, state.O_T_EE_c);
  return snapshot;
}

}  // namespace franka_xr_teleop
