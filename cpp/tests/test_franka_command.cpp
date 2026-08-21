#include "franka_xr_teleop/franka_bridge.hpp"

#include <eigen3/Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

using franka_xr_teleop::CartesianGeneratorState;
using franka_xr_teleop::CartesianPoseGenerator;
using franka_xr_teleop::ControllerOptions;
using franka_xr_teleop::PoseMatrix;
using franka_xr_teleop::advanceCartesianPose;
using franka_xr_teleop::holdTwistExceeded;
using franka_xr_teleop::identityPose;

namespace {

Eigen::Affine3d affine(const PoseMatrix& pose) {
  return Eigen::Affine3d(Eigen::Matrix4d::Map(pose.data()));
}

PoseMatrix targetPose() {
  PoseMatrix target = identityPose();
  Eigen::Map<Eigen::Matrix4d> matrix(target.data());
  matrix(0, 3) = 0.1;
  matrix.block<3, 3>(0, 0) =
      Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return target;
}

double norm3(const std::array<double, 6>& values, std::size_t offset) {
  return Eigen::Map<const Eigen::Vector3d>(values.data() + offset).norm();
}

double deltaNorm3(const std::array<double, 6>& next,
                  const std::array<double, 6>& previous,
                  std::size_t offset) {
  return (Eigen::Map<const Eigen::Vector3d>(next.data() + offset) -
          Eigen::Map<const Eigen::Vector3d>(previous.data() + offset))
      .norm();
}

}  // namespace

int main() {
  assert(!holdTwistExceeded({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}));
  assert(!holdTwistExceeded({0.0009, 0.0, 0.0, 0.0, 0.0, 0.009}));
  assert(holdTwistExceeded({0.0011, 0.0, 0.0, 0.0, 0.0, 0.0}));
  assert(holdTwistExceeded({0.0, 0.0, 0.0, 0.0, 0.0, 0.011}));

  ControllerOptions options;
  options.max_translation_velocity = 0.08;
  options.max_translation_acceleration = 0.2;
  options.max_translation_jerk = 1.0;
  options.max_rotation_velocity = 0.10;
  options.max_rotation_acceleration = 1.0;
  options.max_rotation_jerk = 5.0;

  const PoseMatrix target = targetPose();
  CartesianGeneratorState state;
  state.pose = identityPose();

  const std::array<double, 4> periods{0.001, 0.002, 0.0015, 0.001};
  double previous_translation = 0.0;
  for (int cycle = 0; cycle < 1200; ++cycle) {
    const double dt_sec = periods[static_cast<std::size_t>(cycle) % periods.size()];
    const CartesianGeneratorState next =
        advanceCartesianPose(options, target, state, dt_sec);

    assert(norm3(next.twist, 0) <= options.max_translation_velocity + 1e-12);
    assert(norm3(next.twist, 3) <= options.max_rotation_velocity + 1e-12);
    assert(norm3(next.acceleration, 0) <=
           options.max_translation_acceleration + 1e-12);
    assert(norm3(next.acceleration, 3) <=
           options.max_rotation_acceleration + 1e-12);
    assert(deltaNorm3(next.acceleration, state.acceleration, 0) <=
           options.max_translation_jerk * dt_sec + 1e-12);
    assert(deltaNorm3(next.acceleration, state.acceleration, 3) <=
           options.max_rotation_jerk * dt_sec + 1e-12);
    assert(deltaNorm3(next.twist, state.twist, 0) <=
           options.max_translation_acceleration * dt_sec + 1e-12);
    assert(deltaNorm3(next.twist, state.twist, 3) <=
           options.max_rotation_acceleration * dt_sec + 1e-12);

    const double translation = affine(next.pose).translation().x();
    const double translation_step = translation - previous_translation;
    assert(translation_step >= -1e-12);
    assert(translation_step <= options.max_translation_velocity * dt_sec + 1e-12);

    state = next;
    previous_translation = translation;
  }

  assert(previous_translation > 0.01);
  assert(previous_translation < 0.1 + 1e-12);

  ControllerOptions slow_options = options;
  slow_options.max_translation_velocity = 10.0;
  slow_options.max_translation_acceleration = 10.0;
  slow_options.max_translation_jerk = 10000.0;
  slow_options.trajectory_natural_frequency = 2.0;
  ControllerOptions fast_options = slow_options;
  fast_options.trajectory_natural_frequency = 4.0;
  CartesianGeneratorState zero_state;
  zero_state.pose = identityPose();
  const CartesianGeneratorState slow_step =
      advanceCartesianPose(slow_options, target, zero_state, 0.001);
  const CartesianGeneratorState fast_step =
      advanceCartesianPose(fast_options, target, zero_state, 0.001);
  assert(norm3(fast_step.acceleration, 0) >
         norm3(slow_step.acceleration, 0));
  assert(affine(fast_step.pose).translation().x() >
         affine(slow_step.pose).translation().x());

  CartesianPoseGenerator persistent_generator(options);
  persistent_generator.initialize(identityPose(), {}, {});
  for (int cycle = 0; cycle < 1200; ++cycle) {
    persistent_generator.advance(target, 0.001);
  }
  const double persistent_translation =
      affine(persistent_generator.state().pose).translation().x();
  assert(persistent_translation > 0.01);
  assert(persistent_translation < 0.1 + 1e-12);

  CartesianPoseGenerator settling_generator(options);
  settling_generator.initialize(identityPose(), {}, {});
  double previous_settling_translation = 0.0;
  for (int cycle = 0; cycle < 10000; ++cycle) {
    const auto& settling_state = settling_generator.advance(target, 0.001);
    const double translation =
        affine(settling_state.pose).translation().x();
    assert(translation >= previous_settling_translation - 1e-12);
    assert(translation <= 0.1 + 1e-12);
    previous_settling_translation = translation;
  }
  assert(std::abs(previous_settling_translation - 0.1) < 1e-5);
  assert(norm3(settling_generator.state().twist, 0) < 1e-5);
  assert(norm3(settling_generator.state().acceleration, 0) < 1e-4);

  CartesianPoseGenerator stopping_generator(options);
  std::array<double, 6> moving_twist{};
  moving_twist[2] = -0.05;
  stopping_generator.initialize(identityPose(), moving_twist, {});
  stopping_generator.beginStop();
  double previous_stopping_z = 0.0;
  for (int cycle = 0; cycle < 10000 && stopping_generator.stopping(); ++cycle) {
    const CartesianGeneratorState previous = stopping_generator.state();
    const auto& stopping_state = stopping_generator.advanceStop(0.001);
    const double stopping_z = affine(stopping_state.pose).translation().z();
    assert(stopping_z <= previous_stopping_z + 1e-12);
    assert(stopping_state.twist[2] <= 1e-12);
    assert(deltaNorm3(stopping_state.acceleration, previous.acceleration, 0) <=
           options.max_translation_jerk * 0.001 + 1e-12);
    assert(deltaNorm3(stopping_state.twist, previous.twist, 0) <=
           options.max_translation_acceleration * 0.001 + 1e-12);
    previous_stopping_z = stopping_z;
  }
  assert(!stopping_generator.stopping());
  assert(previous_stopping_z < -0.005);
  assert(norm3(stopping_generator.state().twist, 0) == 0.0);
  assert(norm3(stopping_generator.state().acceleration, 0) == 0.0);

  CartesianPoseGenerator resumable_generator(options);
  resumable_generator.initialize(identityPose(), moving_twist, {});
  resumable_generator.beginStop();
  resumable_generator.advanceStop(0.001);
  const CartesianGeneratorState before_resume = resumable_generator.state();
  resumable_generator.resume();
  assert(!resumable_generator.stopping());
  const auto& resumed_state =
      resumable_generator.advance(before_resume.pose, 0.001);
  assert(deltaNorm3(resumed_state.acceleration,
                    before_resume.acceleration,
                    0) <= options.max_translation_jerk * 0.001 + 1e-12);
  return 0;
}
