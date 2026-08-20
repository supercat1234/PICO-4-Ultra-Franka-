import threading
import time
from types import SimpleNamespace

from franka_xr_teleop.gripper import GripperWorker


class FakeGripperCommandError(RuntimeError):
    pass


class FakeGripper:
    def __init__(
        self,
        *,
        fail_move=False,
        move_result=None,
        grasp_result=True,
        contact_width=None,
        move_error=None,
        grasp_error=None,
    ):
        self.calls = []
        self.thread_ids = []
        self.fail_move = fail_move
        self.move_result = move_result
        self.grasp_result = grasp_result
        self.contact_width = contact_width
        self.move_error = move_error
        self.grasp_error = grasp_error
        self.width = 0.08
        self.is_grasped = False

    def _record(self, call):
        self.calls.append(call)
        self.thread_ids.append(threading.get_ident())

    def move(self, width, speed):
        self._record(("move", width, speed))
        if self.fail_move:
            raise RuntimeError("move failed")
        self.width = self.contact_width if self.contact_width is not None else width
        self.is_grasped = False
        if self.move_error is not None:
            raise self.move_error
        return self.move_result

    def grasp(self, width, speed, force, epsilon_inner, epsilon_outer):
        self._record(
            ("grasp", width, speed, force, epsilon_inner, epsilon_outer)
        )
        self.width = width
        self.is_grasped = self.grasp_result
        if self.grasp_error is not None:
            raise self.grasp_error
        return self.grasp_result

    def read_once(self):
        self._record(("read_once",))
        return SimpleNamespace(width=self.width, is_grasped=self.is_grasped)

    def stop(self):
        self._record(("stop",))


class BlockingGripper(FakeGripper):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def move(self, width, speed):
        self.entered.set()
        assert self.release.wait(timeout=5.0)
        return super().move(width, speed)


def make_worker(backend):
    return GripperWorker(
        backend,
        max_width=0.08,
        speed=0.05,
        initial_width=0.08,
        min_width_delta=0.001,
        force=10.0,
        state_poll_interval_s=0.01,
        nonfatal_command_errors=(FakeGripperCommandError,),
    )


def test_binary_trigger_closes_and_repeated_target_is_suppressed():
    backend = FakeGripper()
    worker = make_worker(backend)
    worker.start()

    assert worker.submit(1.0)
    assert not worker.submit(1.0)
    assert worker.wait_idle(timeout=1.0)

    assert backend.calls == [("move", 0.0, 0.05), ("read_once",)]
    assert worker.accepted_target_width == 0.0
    assert worker.measured_width == 0.0
    worker.close()


def test_zero_trigger_opens_and_all_backend_calls_have_one_owner():
    backend = FakeGripper()
    worker = make_worker(backend)
    main_thread_id = threading.get_ident()
    worker.start()

    assert not worker.submit(0.0)
    assert worker.submit(1.0)
    assert worker.wait_idle(timeout=1.0)
    assert worker.submit(0.0)
    assert worker.wait_idle(timeout=1.0)
    worker.close()

    assert backend.calls == [
        ("move", 0.0, 0.05),
        ("read_once",),
        ("stop",),
        ("move", 0.08, 0.05),
        ("read_once",),
        ("stop",),
    ]
    assert len(set(backend.thread_ids)) == 1
    assert backend.thread_ids[0] != main_thread_id


def test_sub_millimeter_width_change_is_suppressed():
    worker = make_worker(FakeGripper())
    worker.start()

    assert not worker.submit(0.005)
    assert worker.submit(0.025)
    assert worker.wait_idle(timeout=1.0)
    worker.close()


def test_latest_waiting_target_overwrites_older_target():
    backend = BlockingGripper()
    worker = make_worker(backend)
    worker.start()

    assert worker.submit(1.0)
    assert backend.entered.wait(timeout=1.0)
    assert worker.submit(0.25)
    assert worker.submit(0.5)
    assert worker.accepted_target_width == 0.04
    assert not worker.wait_idle(timeout=0.01)

    backend.release.set()
    assert worker.wait_idle(timeout=1.0)
    worker.close()

    moves = [call for call in backend.calls if call[0] == "move"]
    assert moves == [("move", 0.0, 0.05), ("move", 0.04, 0.05)]


def test_failure_is_sticky_and_not_retried():
    backend = FakeGripper(fail_move=True)
    worker = make_worker(backend)
    worker.start()

    assert worker.submit(1.0)
    assert worker.wait_idle(timeout=1.0)
    failure = worker.last_error
    assert isinstance(failure, RuntimeError)
    assert str(failure) == "move failed"

    backend.fail_move = False
    assert worker.submit(0.0)
    assert worker.wait_idle(timeout=1.0)
    assert worker.last_error is failure
    worker.close()


def test_move_false_on_contact_grasps_at_measured_width_without_error():
    backend = FakeGripper(move_result=False, contact_width=0.043)
    worker = make_worker(backend)
    worker.start()
    worker.submit(1.0)
    assert worker.wait_idle(timeout=1.0)

    assert backend.calls == [
        ("move", 0.0, 0.05),
        ("read_once",),
        ("grasp", 0.043, 0.05, 10.0, 0.005, 0.005),
        ("read_once",),
    ]
    assert worker.last_error is None
    assert worker.is_grasped
    assert worker.measured_width == 0.043
    worker.close()


def test_move_command_error_on_contact_is_treated_like_unsuccessful_move():
    backend = FakeGripper(
        contact_width=0.043,
        move_error=FakeGripperCommandError(
            "libfranka gripper: Command failed!"
        ),
    )
    worker = make_worker(backend)
    worker.start()
    worker.submit(1.0)
    assert worker.wait_idle(timeout=1.0)

    assert worker.last_error is None
    assert worker.is_grasped
    assert backend.calls == [
        ("move", 0.0, 0.05),
        ("read_once",),
        ("grasp", 0.043, 0.05, 10.0, 0.005, 0.005),
        ("read_once",),
    ]
    worker.close()


def test_grasp_command_error_is_warning_and_does_not_become_sticky_error():
    backend = FakeGripper(
        move_result=False,
        contact_width=0.043,
        grasp_error=FakeGripperCommandError(
            "libfranka gripper: Command failed!"
        ),
    )
    worker = make_worker(backend)
    worker.start()
    worker.submit(1.0)
    assert worker.wait_idle(timeout=1.0)

    assert worker.last_error is None
    assert worker.take_warning() == "gripper grasp command did not secure an object"
    worker.close()


def test_grasp_rejection_is_a_warning_not_a_sticky_error():
    worker = make_worker(
        FakeGripper(move_result=False, grasp_result=False, contact_width=0.043)
    )
    worker.start()
    worker.submit(1.0)
    assert worker.wait_idle(timeout=1.0)

    assert worker.last_error is None
    assert worker.take_warning() == "gripper grasp command did not secure an object"
    assert worker.take_warning() is None
    worker.close()


def test_lost_object_is_reported_as_warning_without_sticky_error():
    backend = FakeGripper(move_result=False, contact_width=0.043)
    worker = make_worker(backend)
    worker.start()
    worker.submit(1.0)
    assert worker.wait_idle(timeout=1.0)
    assert worker.is_grasped

    backend.is_grasped = False
    warning = None
    deadline = time.monotonic() + 1.0
    while warning is None and time.monotonic() < deadline:
        warning = worker.take_warning()
        time.sleep(0.01)

    assert warning == "gripper lost the grasped object"
    assert worker.last_error is None
    worker.close()


def test_invalid_target_is_rejected():
    worker = make_worker(FakeGripper())
    worker.start()
    for target in (-0.1, 1.1, float("nan")):
        try:
            worker.submit(target)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid target {target}")
    worker.close()


def test_close_stops_and_joins_once_and_is_idempotent():
    backend = FakeGripper()
    worker = make_worker(backend)
    worker.start()

    worker.close()
    worker.close()

    assert backend.calls == [("stop",)]
    assert not worker.is_alive
