import threading
from types import SimpleNamespace

from franka_xr_teleop.gripper import GripperWorker
from franka_xr_teleop.models import GripperCommand


class FakeGripper:
    def __init__(self, *, fail_grasp=False, grasp_result=None):
        self.calls = []
        self.thread_ids = []
        self.fail_grasp = fail_grasp
        self.grasp_result = grasp_result
        self.width = 0.08

    def _record(self, call):
        self.calls.append(call)
        self.thread_ids.append(threading.get_ident())

    def move(self, width, speed):
        self._record(("move", width, speed))
        self.width = width

    def grasp(self, width, speed, force, epsilon_inner, epsilon_outer):
        self._record(
            ("grasp", width, speed, force, epsilon_inner, epsilon_outer)
        )
        if self.fail_grasp:
            raise RuntimeError("grasp failed")
        self.width = width
        return self.grasp_result

    def read_once(self):
        self._record(("read_once",))
        return SimpleNamespace(width=self.width)

    def stop(self):
        self._record(("stop",))


class BlockingGripper(FakeGripper):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def grasp(self, width, speed, force, epsilon_inner, epsilon_outer):
        self.entered.set()
        assert self.release.wait(timeout=5.0)
        super().grasp(width, speed, force, epsilon_inner, epsilon_outer)


def make_worker(backend):
    return GripperWorker(
        backend,
        max_width=0.08,
        speed=0.05,
        force=20.0,
        epsilon_inner=0.005,
        epsilon_outer=0.08,
    )


def test_gripper_worker_submits_each_state_change_once():
    backend = FakeGripper()
    worker = make_worker(backend)
    worker.start()

    assert worker.submit(GripperCommand.GRASP)
    assert not worker.submit(GripperCommand.GRASP)
    assert worker.wait_idle(timeout=1.0)

    assert backend.calls == [
        ("grasp", 0.0, 0.05, 20.0, 0.005, 0.08),
        ("read_once",),
    ]
    assert worker.accepted_target_width == 0.0
    assert worker.measured_width == 0.0
    worker.close()


def test_open_uses_configured_width_and_all_backend_calls_have_one_owner():
    backend = FakeGripper()
    worker = make_worker(backend)
    main_thread_id = threading.get_ident()
    worker.start()

    assert worker.submit(GripperCommand.OPEN)
    assert worker.wait_idle(timeout=1.0)
    assert worker.accepted_target_width == 0.08
    worker.close()

    assert backend.calls == [("move", 0.08, 0.05), ("read_once",), ("stop",)]
    assert len(set(backend.thread_ids)) == 1
    assert backend.thread_ids[0] != main_thread_id


def test_failure_is_sticky_and_a_command_is_never_retried():
    backend = FakeGripper(fail_grasp=True)
    worker = make_worker(backend)
    worker.start()

    assert worker.submit(GripperCommand.GRASP)
    assert worker.wait_idle(timeout=1.0)
    failure = worker.last_error
    assert isinstance(failure, RuntimeError)
    assert str(failure) == "grasp failed"

    backend.fail_grasp = False
    assert worker.submit(GripperCommand.OPEN)
    assert worker.wait_idle(timeout=1.0)
    assert worker.last_error is failure
    worker.close()

    assert backend.calls == [
        ("grasp", 0.0, 0.05, 20.0, 0.005, 0.08),
        ("move", 0.08, 0.05),
        ("read_once",),
        ("stop",),
    ]


def test_false_backend_result_is_a_sticky_failure():
    worker = make_worker(FakeGripper(grasp_result=False))
    worker.start()
    worker.submit(GripperCommand.GRASP)
    assert worker.wait_idle(timeout=1.0)
    assert isinstance(worker.last_error, RuntimeError)
    worker.close()


def test_queue_capacity_is_two_and_submit_never_blocks_on_overflow():
    backend = BlockingGripper()
    worker = make_worker(backend)
    worker.start()

    assert worker.submit(GripperCommand.GRASP)
    assert backend.entered.wait(timeout=1.0)
    assert worker.submit(GripperCommand.OPEN)
    assert worker.submit(GripperCommand.GRASP)
    assert not worker.submit(GripperCommand.OPEN)
    assert worker.accepted_target_width == 0.0
    assert not worker.wait_idle(timeout=0.01)

    backend.release.set()
    assert worker.wait_idle(timeout=1.0)
    worker.close()


def test_close_stops_and_joins_once_and_is_idempotent():
    backend = FakeGripper()
    worker = make_worker(backend)
    worker.start()

    worker.close()
    worker.close()

    assert backend.calls == [("stop",)]
    assert not worker.is_alive
