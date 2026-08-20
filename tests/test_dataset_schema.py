from franka_xr_teleop.dataset_schema import FEATURES


def test_feature_schema_keeps_only_canonical_policy_state():
    assert FEATURES["observation.state"]["shape"] == (7,)
    assert FEATURES["action"]["shape"] == (7,)
    assert "diagnostic.robot.joint_position" in FEATURES
    assert "observation.joint_position" not in FEATURES
    assert FEATURES["control.capture_monotonic_ns"]["dtype"] == "int64"


def test_feature_schema_contains_exact_first_phase_fields():
    assert FEATURES == {
        "observation.state": {"dtype": "float32", "shape": (7,)},
        "action": {"dtype": "float32", "shape": (7,)},
        "diagnostic.robot.joint_position": {
            "dtype": "float32",
            "shape": (7,),
        },
        "diagnostic.robot.joint_velocity": {
            "dtype": "float32",
            "shape": (7,),
        },
        "diagnostic.robot.ee_pose_quaternion": {
            "dtype": "float32",
            "shape": (7,),
        },
        "diagnostic.robot.gripper_width": {
            "dtype": "float32",
            "shape": (1,),
        },
        "diagnostic.robot.gripper_is_grasped": {
            "dtype": "bool",
            "shape": (1,),
        },
        "diagnostic.robot.timestamp_ns": {"dtype": "int64", "shape": (1,)},
        "teleop.right_controller_pose": {"dtype": "float32", "shape": (7,)},
        "teleop.trigger": {"dtype": "float32", "shape": (1,)},
        "teleop.grip": {"dtype": "bool", "shape": (1,)},
        "teleop.xr_timestamp_ns": {"dtype": "int64", "shape": (1,)},
        "control.applied_target": {"dtype": "float32", "shape": (7,)},
        "control.mode": {"dtype": "int64", "shape": (1,)},
        "control.capture_monotonic_ns": {"dtype": "int64", "shape": (1,)},
    }
