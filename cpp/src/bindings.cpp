#include "franka_xr_teleop/franka_bridge.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <franka/exception.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace py = pybind11;
using franka_xr_teleop::PoseMatrix;

namespace {

PoseMatrix poseFromNumpy(const py::array& pose) {
  auto values = py::array_t<double, py::array::forcecast>::ensure(pose);
  if (!values || values.ndim() != 2 || values.shape(0) != 4 || values.shape(1) != 4) {
    throw std::invalid_argument("pose must have shape (4, 4)");
  }
  const auto matrix = values.unchecked<2>();
  PoseMatrix row_major{};
  for (py::ssize_t row = 0; row < 4; ++row) {
    for (py::ssize_t column = 0; column < 4; ++column) {
      const double value = matrix(row, column);
      if (!std::isfinite(value)) {
        throw std::invalid_argument("pose must contain only finite values");
      }
      row_major[static_cast<std::size_t>(row * 4 + column)] = value;
    }
  }
  if (std::abs(matrix(3, 0)) > 1e-9 || std::abs(matrix(3, 1)) > 1e-9 ||
      std::abs(matrix(3, 2)) > 1e-9 || std::abs(matrix(3, 3) - 1.0) > 1e-9) {
    throw std::invalid_argument("pose must be a homogeneous 4x4 transform");
  }
  return franka_xr_teleop::fromRowMajor(row_major);
}

py::array_t<double> poseToNumpy(const PoseMatrix& column_major) {
  py::array_t<double> output({4, 4});
  auto matrix = output.mutable_unchecked<2>();
  for (py::ssize_t row = 0; row < 4; ++row) {
    for (py::ssize_t column = 0; column < 4; ++column) {
      matrix(row, column) =
          column_major[static_cast<std::size_t>(column * 4 + row)];
    }
  }
  return output;
}

template <std::size_t Size>
py::array_t<double> arrayToNumpy(const std::array<double, Size>& input) {
  py::array_t<double> output(Size);
  auto values = output.template mutable_unchecked<1>();
  for (std::size_t index = 0; index < Size; ++index) {
    values(static_cast<py::ssize_t>(index)) = input[index];
  }
  return output;
}

}  // namespace

PYBIND11_MODULE(_franka_bridge, module) {
  using franka_xr_teleop::CartesianPoseJointImpedance;
  using franka_xr_teleop::ControllerOptions;
  using franka_xr_teleop::FrankaGripper;
  using franka_xr_teleop::GripperSnapshot;
  using franka_xr_teleop::StateSnapshot;

  py::register_exception<franka::CommandException>(
      module, "GripperCommandException", PyExc_RuntimeError);

  py::class_<ControllerOptions>(module, "ControllerOptions")
      .def(py::init([](std::uint64_t watchdog_ms,
                       bool realtime,
                       double max_translation_velocity,
                       double max_translation_acceleration,
                       double max_translation_jerk,
                       double max_rotation_velocity,
                       double max_rotation_acceleration,
                       double max_rotation_jerk,
                       double trajectory_natural_frequency,
                       double cartesian_filter_cutoff_hz) {
             return ControllerOptions{watchdog_ms,
                                      realtime,
                                      max_translation_velocity,
                                      max_translation_acceleration,
                                      max_translation_jerk,
                                      max_rotation_velocity,
                                      max_rotation_acceleration,
                                      max_rotation_jerk,
                                      trajectory_natural_frequency,
                                      cartesian_filter_cutoff_hz};
           }),
           py::arg("watchdog_ms") = 100,
           py::arg("realtime") = true,
           py::arg("max_translation_velocity") = 0.05,
           py::arg("max_translation_acceleration") = 0.2,
           py::arg("max_translation_jerk") = 1.0,
           py::arg("max_rotation_velocity") = 0.3,
           py::arg("max_rotation_acceleration") = 1.0,
           py::arg("max_rotation_jerk") = 5.0,
           py::arg("trajectory_natural_frequency") = 2.0,
           py::arg("cartesian_filter_cutoff_hz") = 10.0)
      .def_readwrite("watchdog_ms", &ControllerOptions::watchdog_ms)
      .def_readwrite("realtime", &ControllerOptions::realtime)
      .def_readwrite("max_translation_velocity",
                     &ControllerOptions::max_translation_velocity)
      .def_readwrite("max_translation_acceleration",
                     &ControllerOptions::max_translation_acceleration)
      .def_readwrite("max_translation_jerk", &ControllerOptions::max_translation_jerk)
      .def_readwrite("max_rotation_velocity", &ControllerOptions::max_rotation_velocity)
      .def_readwrite("max_rotation_acceleration",
                     &ControllerOptions::max_rotation_acceleration)
      .def_readwrite("max_rotation_jerk", &ControllerOptions::max_rotation_jerk)
      .def_readwrite("trajectory_natural_frequency",
                     &ControllerOptions::trajectory_natural_frequency)
      .def_readwrite("cartesian_filter_cutoff_hz",
                     &ControllerOptions::cartesian_filter_cutoff_hz);

  py::class_<StateSnapshot>(module, "StateSnapshot")
      .def_property_readonly("pose", [](const StateSnapshot& state) {
        return poseToNumpy(state.pose);
      })
      .def_property_readonly("desired_pose", [](const StateSnapshot& state) {
        return poseToNumpy(state.desired_pose);
      })
      .def_property_readonly("commanded_pose", [](const StateSnapshot& state) {
        return poseToNumpy(state.commanded_pose);
      })
      .def_property_readonly("generator_pose", [](const StateSnapshot& state) {
        return poseToNumpy(state.generator_pose);
      })
      .def_property_readonly("desired_velocity", [](const StateSnapshot& state) {
        return arrayToNumpy(state.desired_velocity);
      })
      .def_property_readonly("commanded_velocity", [](const StateSnapshot& state) {
        return arrayToNumpy(state.commanded_velocity);
      })
      .def_property_readonly("commanded_acceleration", [](const StateSnapshot& state) {
        return arrayToNumpy(state.commanded_acceleration);
      })
      .def_property_readonly("q", [](const StateSnapshot& state) {
        return arrayToNumpy(state.q);
      })
      .def_property_readonly("dq", [](const StateSnapshot& state) {
        return arrayToNumpy(state.dq);
      })
      .def_property_readonly("wrench", [](const StateSnapshot& state) {
        return arrayToNumpy(state.wrench);
      })
      .def_readonly("timestamp_ns", &StateSnapshot::timestamp_ns)
      .def_readonly("control_command_success_rate",
                    &StateSnapshot::control_command_success_rate)
      .def_readonly("dt_sec", &StateSnapshot::dt_sec)
      .def_readonly("watchdog_expired", &StateSnapshot::watchdog_expired)
      .def_readonly("controller_active", &StateSnapshot::controller_active)
      .def_readonly("worker_error", &StateSnapshot::worker_error);

  py::class_<CartesianPoseJointImpedance>(module, "CartesianPoseJointImpedance")
      .def(py::init<std::string, ControllerOptions>(),
           py::arg("hostname"),
           py::arg("options") = ControllerOptions{})
      .def("start", &CartesianPoseJointImpedance::start)
      .def("set_target",
           [](CartesianPoseJointImpedance& controller,
              const py::array& pose,
              std::uint64_t heartbeat_ns) {
             controller.setTarget(poseFromNumpy(pose), heartbeat_ns);
           },
           py::arg("pose"),
           py::arg("heartbeat_ns"))
      .def("hold", &CartesianPoseJointImpedance::hold)
      .def("get_state", &CartesianPoseJointImpedance::getState)
      .def("request_stop", [](CartesianPoseJointImpedance& controller) {
        py::gil_scoped_release release;
        controller.requestStop();
      });

  py::class_<GripperSnapshot>(module, "GripperSnapshot")
      .def_readonly("width", &GripperSnapshot::width)
      .def_readonly("max_width", &GripperSnapshot::max_width)
      .def_readonly("is_grasped", &GripperSnapshot::is_grasped)
      .def_readonly("temperature", &GripperSnapshot::temperature)
      .def_readonly("timestamp_ns", &GripperSnapshot::timestamp_ns);

  py::class_<FrankaGripper>(module, "FrankaGripper")
      .def(py::init<const std::string&>(), py::arg("hostname"))
      .def("homing", [](const FrankaGripper& gripper) {
        py::gil_scoped_release release;
        return gripper.homing();
      })
      .def("grasp",
           [](const FrankaGripper& gripper,
              double width,
              double speed,
              double force,
              double epsilon_inner,
              double epsilon_outer) {
             py::gil_scoped_release release;
             return gripper.grasp(width, speed, force, epsilon_inner, epsilon_outer);
           },
           py::arg("width"),
           py::arg("speed"),
           py::arg("force"),
           py::arg("epsilon_inner") = 0.005,
           py::arg("epsilon_outer") = 0.005)
      .def("move",
           [](const FrankaGripper& gripper, double width, double speed) {
             py::gil_scoped_release release;
             return gripper.move(width, speed);
           })
      .def("stop", [](const FrankaGripper& gripper) {
        py::gil_scoped_release release;
        return gripper.stop();
      })
      .def("read_once", [](const FrankaGripper& gripper) {
        py::gil_scoped_release release;
        return gripper.readOnce();
      });

  module.def(
      "read_robot_state_once",
      [](const std::string& hostname, bool realtime) {
        py::gil_scoped_release release;
        return franka_xr_teleop::readRobotStateOnce(hostname, realtime);
      },
      py::arg("hostname"),
      py::arg("realtime") = false);
}
