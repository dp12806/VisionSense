"""CameraManager / VisionWorker lifecycle with a mocked ``cv2.VideoCapture``.

SIMULATED: no real camera and no MediaPipe model is touched.  ``cv2.VideoCapture``
and ``HandDetector`` are replaced by scripted fakes inside
``visionsense.vision.camera_manager``.  Live-hardware behaviour (real DirectShow
drivers, privacy-setting blocks) is NOT covered here.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import visionsense.vision.camera_manager as cm


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


class FakeCap:
    """Scripted capture device.  ``frames``: number of good frames before failing
    (``None`` = deliver forever)."""

    instances = []

    def __init__(self, index=0, backend=None, *, opened=True, frames=None):
        self.index, self.opened, self.frames = index, opened, frames
        self.reads = 0
        self.released = 0
        self.props = {}
        FakeCap.instances.append(self)

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def read(self):
        if not self.opened:
            return False, None
        if self.frames is not None and self.reads >= self.frames:
            time.sleep(0.001)
            return False, None
        self.reads += 1
        time.sleep(0.002)
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        self.released += 1


class FakeDetector:
    closed = 0

    def __init__(self, *a, **k):
        pass

    def detect(self, rgb):
        return []

    def close(self):
        FakeDetector.closed += 1


@pytest.fixture
def fake_cv(monkeypatch, qapp):
    """Install fakes; returns a config dict the test can tweak before starting."""
    FakeCap.instances = []
    FakeDetector.closed = 0
    cfg = dict(opened=True, frames=None)
    monkeypatch.setattr(cm.cv2, "VideoCapture",
                        lambda i=0, b=None: FakeCap(i, b, **cfg))
    monkeypatch.setattr(cm, "HandDetector", FakeDetector)
    return cfg


def _wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _collect(worker):
    ev = dict(frames=[], errors=[], lost=[])
    # DirectConnection: slot runs in the worker thread, no event loop needed.
    worker.result_ready.connect(lambda r: (ev["frames"].append(r), worker.ack()), Qt.DirectConnection)
    worker.error_occurred.connect(ev["errors"].append, Qt.DirectConnection)
    worker.camera_lost.connect(ev["lost"].append, Qt.DirectConnection)
    return ev


# ---------------------------------------------------------------- lifecycle
def test_acquire_starts_worker_and_release_frees_camera(fake_cv):
    mgr = cm.CameraManager()
    assert not mgr.is_running and mgr.owner is None and mgr.worker is None
    w = mgr.acquire("sign", camera_index=2, resolution=(320, 240))
    ev = _collect(w)
    assert _wait(lambda: ev["frames"]), "no frame delivered"
    assert mgr.is_running and mgr.owner == "sign"
    cap = FakeCap.instances[0]
    assert cap.index == 2
    assert cap.props[cm.cv2.CAP_PROP_FRAME_WIDTH] == 320 and cap.props[cm.cv2.CAP_PROP_FRAME_HEIGHT] == 240
    fr = ev["frames"][0]
    assert fr.frame_size == (64, 48) and not fr.image.isNull()

    mgr.release()
    assert not mgr.is_running and mgr.owner is None and mgr.worker is None
    assert cap.released >= 1 and FakeDetector.closed == 1


def test_release_is_idempotent_and_safe_when_idle(fake_cv):
    mgr = cm.CameraManager()
    mgr.release()
    mgr.release("anyone")
    mgr.acquire("sign")
    assert _wait(lambda: FakeCap.instances)
    mgr.release()
    mgr.release()
    assert FakeCap.instances[0].released == 1


def test_acquire_same_owner_returns_same_worker_no_second_capture(fake_cv):
    mgr = cm.CameraManager()
    w1 = mgr.acquire("sign")
    assert _wait(lambda: mgr.is_running)
    w2 = mgr.acquire("sign")
    assert w1 is w2
    mgr.release()
    assert len(FakeCap.instances) == 1


def test_release_by_non_owner_is_ignored(fake_cv):
    mgr = cm.CameraManager()
    mgr.acquire("sign")
    assert _wait(lambda: mgr.is_running)
    mgr.release("learning")
    assert mgr.is_running and mgr.owner == "sign"
    mgr.release("sign")
    assert not mgr.is_running


def test_acquire_by_other_owner_steals_camera_and_runs_callback(fake_cv):
    mgr = cm.CameraManager()
    called = []
    w1 = mgr.acquire("sign", on_forced_release=lambda: called.append("sign"))
    assert _wait(lambda: mgr.is_running)
    w2 = mgr.acquire("learning")
    assert called == ["sign"]
    assert w2 is not w1 and not w1.isRunning()
    assert _wait(lambda: mgr.owner == "learning")
    mgr.release()
    assert all(c.released >= 1 for c in FakeCap.instances)


def test_release_callback_exception_does_not_propagate(fake_cv):
    mgr = cm.CameraManager()

    def boom():
        raise RuntimeError("cb failed")

    mgr.acquire("sign", on_forced_release=boom)
    assert _wait(lambda: mgr.is_running)
    mgr.release()                      # must not raise
    assert not mgr.is_running


# ---------------------------------------------------------------- failures
def test_unopenable_camera_emits_error_and_releases(fake_cv):
    fake_cv["opened"] = False
    mgr = cm.CameraManager()
    w = mgr.acquire("sign", camera_index=7)
    ev = _collect(w)
    assert w.wait(5000)
    assert len(ev["errors"]) == 1 and "Cannot open camera 7" in ev["errors"][0]
    assert not ev["frames"]
    assert FakeCap.instances[0].released == 1
    assert not mgr.is_running          # thread finished -> manager reports not running
    mgr.release()                      # still safe afterwards


def test_detector_init_failure_releases_camera_and_reports(monkeypatch, fake_cv):
    def bad(*a, **k):
        raise RuntimeError("no model file")
    monkeypatch.setattr(cm, "HandDetector", bad)
    mgr = cm.CameraManager()
    w = mgr.acquire("sign")
    ev = _collect(w)
    assert w.wait(5000)
    assert "Hand detector failed to start: no model file" in ev["errors"][0]
    assert FakeCap.instances[0].released == 1


def test_camera_disconnect_emits_camera_lost_and_cleans_up(fake_cv):
    fake_cv["frames"] = 5              # device delivers 5 frames then dies (unplugged)
    mgr = cm.CameraManager()
    w = mgr.acquire("learning")
    ev = _collect(w)
    assert w.wait(10000), "worker should stop itself after repeated read failures"
    assert len(ev["lost"]) == 1 and "stopped delivering frames" in ev["lost"][0]
    assert not ev["errors"]
    cap = FakeCap.instances[0]
    assert cap.released == 1 and FakeDetector.closed == 1
    assert cap.reads == 5
    mgr.release("learning")             # UI handler path
    assert mgr.worker is None


def test_transient_read_failures_below_limit_do_not_disconnect(fake_cv, monkeypatch):
    """Fewer than _MAX_READ_FAILURES consecutive failures must be tolerated."""
    seq = {"n": 0}

    class Flaky(FakeCap):
        def read(self):
            seq["n"] += 1
            if 3 <= seq["n"] <= 10:
                return False, None
            return super().read()

    monkeypatch.setattr(cm.cv2, "VideoCapture", lambda i=0, b=None: Flaky(i, b))
    mgr = cm.CameraManager()
    w = mgr.acquire("sign")
    ev = _collect(w)
    assert _wait(lambda: len(ev["frames"]) >= 3)
    assert not ev["lost"]
    mgr.release()


def test_stop_flag_stops_worker_without_manager(fake_cv):
    w = cm.VisionWorker()
    ev = _collect(w)
    w.start()
    assert _wait(lambda: ev["frames"])
    w.request_stop()
    assert w.wait(5000)
    assert FakeCap.instances[0].released == 1


def test_backpressure_drops_frames_until_ack(fake_cv):
    w = cm.VisionWorker()
    got = []
    w.result_ready.connect(got.append, Qt.DirectConnection)   # never acks
    w.start()
    assert _wait(lambda: got)
    reads_after_first = FakeCap.instances[0].reads
    time.sleep(0.15)
    assert len(got) == 1, "worker must not emit again before ack()"
    assert FakeCap.instances[0].reads > reads_after_first      # but it keeps reading
    w.ack()
    assert _wait(lambda: len(got) == 2)
    w.request_stop()
    assert w.wait(5000)


def test_list_available_cameras_releases_every_probe(monkeypatch):
    opened_idx = {0, 2}
    made = []

    def factory(i=0, b=None):
        c = FakeCap(i, b, opened=i in opened_idx)
        made.append(c)
        return c

    monkeypatch.setattr(cm.cv2, "VideoCapture", factory)
    assert cm.CameraManager.list_available_cameras(4) == [0, 2]
    assert len(made) == 4 and all(c.released == 1 for c in made)


def test_stuck_worker_is_terminated_after_timeout():
    """A worker that ignores the stop request is force-terminated (release timeout path)."""
    class Stuck:
        terminated = False
        waits = []

        def request_stop(self):
            pass

        def wait(self, ms):
            Stuck.waits.append(ms)
            return Stuck.terminated

        def terminate(self):
            Stuck.terminated = True

    mgr = cm.CameraManager()
    mgr._worker, mgr._owner = Stuck(), "sign"
    mgr._release_cb = None
    mgr.release(timeout_ms=10)
    assert Stuck.terminated and Stuck.waits[0] == 10
    assert mgr.worker is None
