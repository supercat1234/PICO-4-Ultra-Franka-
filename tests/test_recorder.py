import sys
import threading
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from franka_xr_teleop.dataset_schema import FEATURES
from franka_xr_teleop.recorder import (
    AsyncEpisodeRecorder,
    LeRobotBackend,
    RecorderOverflow,
    RecorderPoisoned,
)


def frame(index):
    values = {}
    for name, feature in FEATURES.items():
        dtype = np.dtype(feature["dtype"])
        values[name] = np.full(feature["shape"], index, dtype=dtype)
    values["task"] = "caller-supplied task"
    return values


class FakeDatasetBackend:
    def __init__(self, *, fail_save=False):
        self.frames = []
        self.saved_episodes = 0
        self.clear_calls = 0
        self.finalize_calls = 0
        self.fail_save = fail_save
        self.writer_thread_ids = []

    def _called(self):
        self.writer_thread_ids.append(threading.get_ident())

    def add_frame(self, value):
        self._called()
        self.frames.append(value)

    def save_episode(self):
        self._called()
        if self.fail_save:
            raise RuntimeError("save failed")
        self.saved_episodes += 1

    def abort_episode(self):
        self._called()
        self.clear_calls += 1

    def finalize(self):
        self._called()
        self.finalize_calls += 1


class BlockingFakeDatasetBackend(FakeDatasetBackend):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self._release = threading.Event()

    def add_frame(self, value):
        self.entered.set()
        assert self._release.wait(timeout=5)
        super().add_frame(value)

    def release(self):
        self._release.set()


def test_records_fifo_on_one_writer_thread_and_acknowledges_save_and_close():
    backend = FakeDatasetBackend()
    recorder = AsyncEpisodeRecorder(backend, frame_capacity=2)
    main_thread_id = threading.get_ident()

    recorder.start_episode("pick cube")
    recorder.add_frame(frame(0))
    recorder.add_frame(frame(1))
    recorder.save_episode()
    recorder.close()
    recorder.close()

    assert [value["action"][0] for value in backend.frames] == [0, 1]
    assert [value["task"] for value in backend.frames] == ["pick cube"] * 2
    assert backend.saved_episodes == 1
    assert backend.clear_calls == 0
    assert backend.finalize_calls == 1
    assert len(set(backend.writer_thread_ids)) == 1
    assert backend.writer_thread_ids[0] != main_thread_id


def test_queue_overflow_invalidates_whole_episode_and_holds():
    backend = BlockingFakeDatasetBackend()
    recorder = AsyncEpisodeRecorder(backend, frame_capacity=1)
    recorder.start_episode("pick cube")
    recorder.add_frame(frame(0))
    assert backend.entered.wait(timeout=5)

    with pytest.raises(RecorderOverflow):
        recorder.add_frame(frame(1))

    backend.release()
    recorder.wait_idle()
    assert backend.saved_episodes == 0
    assert backend.clear_calls == 1
    assert recorder.poisoned
    recorder.close()


def test_save_failure_poison_is_sticky_and_is_never_retried():
    backend = FakeDatasetBackend(fail_save=True)
    recorder = AsyncEpisodeRecorder(backend)
    recorder.start_episode("move safely")
    recorder.add_frame(frame(0))

    with pytest.raises(RecorderPoisoned, match="save failed"):
        recorder.save_episode()
    with pytest.raises(RecorderPoisoned, match="save failed"):
        recorder.save_episode()

    assert backend.saved_episodes == 0
    assert recorder.poisoned
    assert sum(
        thread_id is not None for thread_id in backend.writer_thread_ids
    ) == 2
    recorder.close()


def test_abort_and_close_are_acknowledged_and_idempotent():
    backend = FakeDatasetBackend()
    recorder = AsyncEpisodeRecorder(backend)
    recorder.start_episode("discard me")
    recorder.add_frame(frame(0))

    recorder.abort_episode()
    recorder.close()
    recorder.close()

    assert backend.clear_calls == 1
    assert backend.finalize_calls == 1


def test_lerobot_backend_is_lazy_and_uses_exact_v3_calls(monkeypatch, tmp_path):
    created = {}

    class FakeLeRobotDataset:
        @classmethod
        def create(cls, **kwargs):
            created.update(kwargs)
            return cls()

        def __init__(self):
            self.frames = []
            self.save_kwargs = []
            self.clear_kwargs = []
            self.finalize_calls = 0

        def add_frame(self, value):
            self.frames.append(value)

        def save_episode(self, **kwargs):
            self.save_kwargs.append(kwargs)

        def clear_episode_buffer(self, **kwargs):
            self.clear_kwargs.append(kwargs)

        def finalize(self):
            self.finalize_calls += 1

    backend = LeRobotBackend(repo_id="local/franka-test", root=tmp_path)
    assert created == {}

    lerobot = ModuleType("lerobot")
    datasets = ModuleType("lerobot.datasets")
    module = ModuleType("lerobot.datasets.lerobot_dataset")
    module.LeRobotDataset = FakeLeRobotDataset
    monkeypatch.setitem(sys.modules, "lerobot", lerobot)
    monkeypatch.setitem(sys.modules, "lerobot.datasets", datasets)
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", module)

    source = frame(3)
    original_action = source["action"]
    backend.add_frame(source)
    backend.save_episode()
    backend.abort_episode()
    backend.finalize()
    backend.finalize()

    assert created == {
        "repo_id": "local/franka-test",
        "fps": 30,
        "features": FEATURES,
        "root": Path(tmp_path),
        "robot_type": "franka_cartesian_xr",
        "use_videos": False,
    }
    dataset = backend._dataset
    assert set(dataset.frames[0]) == {*FEATURES, "task"}
    for name, feature in FEATURES.items():
        value = dataset.frames[0][name]
        assert isinstance(value, np.ndarray)
        assert value.shape == feature["shape"]
        assert value.dtype == np.dtype(feature["dtype"])
    assert dataset.frames[0]["action"] is not original_action
    assert dataset.save_kwargs == [{"parallel_encoding": True}]
    assert dataset.clear_kwargs == [{"delete_images": True}]
    assert dataset.finalize_calls == 1


def test_real_lerobot_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "huggingface"))
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "dataset"
    recorder = AsyncEpisodeRecorder(
        LeRobotBackend(repo_id="local/franka-test", root=root)
    )
    recorder.start_episode("move safely")
    recorder.add_frame(frame(0))
    recorder.save_episode()
    recorder.close()

    loaded = LeRobotDataset("local/franka-test", root=root)
    assert len(loaded) == 1
    assert loaded[0]["action"].shape == (7,)
