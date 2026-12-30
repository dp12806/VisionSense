"""The single-screen window: language dropdown, camera start/stop, ASL spelling tools, clean shutdown.

SIMULATED: runs on Qt's ``offscreen`` platform.  ``cv2.VideoCapture`` and ``HandDetector`` are replaced by
fakes, models are small stubs, the config file is never saved, and the database / runtime stats live in
``tmp_path``.  Not covered: real window rendering and real camera drivers.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

import visionsense.app as app_mod
import visionsense.vision.camera_manager as cam
from visionsense.storage.database import DatabaseManager
from visionsense.training.model_manager import ModelManager
from visionsense.ui.context import AppContext
from visionsense.ui.main_window import MainWindow
from visionsense.utils.config_loader import ConfigManager
from visionsense.utils.runtime_stats import RuntimeStats


# ---------------------------------------------------------------- fakes
class FakeCap:
    instances = []

    def __init__(self, index=0, backend=None):
        self.released = 0
        FakeCap.instances.append(self)

    def isOpened(self): return True
    def set(self, *a): return True

    def read(self):
        time.sleep(0.005)
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self): self.released += 1


class FakeDetector:
    def __init__(self, *a, **k): pass
    def detect(self, rgb): return []
    def close(self): pass


class _StubDynamic:
    """Stand-in Indian-sign model (only the surface the studio / engine touch)."""

    input_dim, seq_len = 140, 30

    def get_classes(self): return ["Hello", "Thanks"]
    def predict_proba_batch(self, x): return np.tile([0.9, 0.1], (len(x), 1))


class _StubStatic:
    """Stand-in ASL model."""

    def get_classes(self): return ["A", "B", "1"]
    def predict_proba_batch(self, x): return np.tile([0.9, 0.05, 0.05], (len(x), 1))


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def ctx(qapp, monkeypatch, tmp_path):
    FakeCap.instances = []
    monkeypatch.setattr(cam.cv2, "VideoCapture", lambda i=0, b=None: FakeCap(i, b))
    monkeypatch.setattr(cam, "HandDetector", FakeDetector)
    # Never overwrite the user's real settings.yaml.
    monkeypatch.setattr(ConfigManager, "save_settings", lambda self: None)
    monkeypatch.setattr(ConfigManager, "save", lambda self: None)
    c = AppContext(
        config=ConfigManager(),
        db=DatabaseManager(str(tmp_path / "t.db")),
        models=ModelManager(tmp_path),                       # empty -> all models "missing"
        runtime=RuntimeStats(tmp_path / "rt.json"),
    )
    c.config.set("ui.language", "asl")
    yield c
    c.camera.release()


def _stub_models(ctx, monkeypatch, isl=True, asl=True):
    """Make the (empty, temporary) ModelManager hand out stub models."""
    real_load = ctx.models.load

    def load(kind, *a, **k):
        if kind == "dynamic":
            return _StubDynamic() if isl else None
        if kind == "asl":
            return _StubStatic() if asl else None
        return real_load(kind, *a, **k)

    def vocab(kind="dynamic"):
        if kind == "asl":
            return [{"name": n, "type": "static"} for n in ("A", "B", "1")] if asl else []
        return [{"name": "Hello", "type": "dynamic"}] if isl else []
    monkeypatch.setattr(ctx.models, "load", load)
    monkeypatch.setattr(ctx.models, "vocabulary", vocab)


@pytest.fixture
def win(ctx):
    w = MainWindow(ctx)
    yield w
    w.cleanup()
    w.deleteLater()


@pytest.fixture
def studio(ctx, monkeypatch):
    """The screen, with stub models, on Indian Sign Language."""
    _stub_models(ctx, monkeypatch)
    w = MainWindow(ctx)
    w.studio.set_language("isl")
    yield w.studio
    w.cleanup()
    w.deleteLater()


@pytest.fixture
def asl(ctx, monkeypatch):
    """The screen, with stub models, on American Sign Language."""
    _stub_models(ctx, monkeypatch)
    w = MainWindow(ctx)
    w.studio.set_language("isl")
    w.studio.set_language("asl")
    yield w.studio
    w.cleanup()
    w.deleteLater()


def _wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        QApplication.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


# ---------------------------------------------------------------- one window, one screen
def test_window_is_one_screen_with_a_language_dropdown(win):
    studio = win.studio
    assert win.centralWidget().findChild(type(studio)) is studio
    assert [studio.lang.itemData(i) for i in range(studio.lang.count())] == ["asl", "isl"]
    assert not hasattr(win, "navigate") and not hasattr(win, "stack")


def test_removed_screens_are_gone():
    import importlib

    for mod in ("dashboard", "learning_center", "analytics", "settings"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(f"visionsense.ui.{mod}")


def test_screen_has_no_accuracy_threshold_fps_or_history_widgets(win):
    studio = win.studio
    for name in ("thr", "thr_lbl", "conf_bar", "fps_lbl", "hand_pill", "history", "model_banner", "save_btn"):
        assert not hasattr(studio, name), name


def test_default_mode_is_alphabet_and_numbers_and_names_have_no_country(win):
    labels = [win.studio.lang.itemText(i) for i in range(win.studio.lang.count())]
    assert labels == ["Alphabet & Numbers", "Words & Gestures"]
    assert not any(w in l.lower() for l in labels for w in ("american", "indian"))
    assert win.studio.language() == "asl"
    assert win.studio.asl_tools.isVisibleTo(win.studio)


def test_language_choice_is_remembered_in_the_config(studio, ctx):
    studio.set_language("asl")
    assert ctx.config.get("ui.language") == "asl"
    studio.set_language("isl")
    assert ctx.config.get("ui.language") == "isl"


# ---------------------------------------------------------------- camera
def test_start_button_starts_camera_and_recognition_and_stop_releases_it(studio, ctx):
    assert studio.start_btn.isEnabled() and not studio.stop_btn.isVisibleTo(studio)
    studio.start_btn.click()
    assert _wait(lambda: ctx.camera.is_running)
    assert ctx.camera.owner == "sign" and studio._recognising
    assert studio.stop_btn.isVisibleTo(studio) and not studio.start_btn.isVisibleTo(studio)
    assert "raise your hands" in studio.banner.text().lower()
    studio.stop_btn.click()
    assert not ctx.camera.is_running and not studio._recognising
    assert studio.start_btn.isVisibleTo(studio)
    assert FakeCap.instances and all(c.released >= 1 for c in FakeCap.instances)


def test_without_a_model_the_screen_says_so_and_cannot_start(ctx, monkeypatch):
    _stub_models(ctx, monkeypatch, isl=False, asl=False)
    w = MainWindow(ctx)
    try:
        studio = w.studio
        assert not studio.start_btn.isEnabled()
        assert "missing" in studio.banner.text().lower()
        studio.start_camera()
        assert not ctx.camera.is_running
    finally:
        w.cleanup()


def test_switching_language_while_the_camera_runs_restarts_it(studio, ctx):
    studio.start_btn.click()
    assert _wait(lambda: ctx.camera.is_running)
    studio.set_language("asl")
    assert _wait(lambda: ctx.camera.is_running) and studio.language() == "asl"
    assert studio._recognising
    studio.stop_camera()


# ---------------------------------------------------------------- shutdown
def test_close_event_releases_camera_and_closes_db(ctx, monkeypatch):
    _stub_models(ctx, monkeypatch)
    w = MainWindow(ctx)
    ctx.runtime.frame("sign", 30.0, 5.0)                  # save() is a no-op when empty
    w.studio.set_language("isl")
    w.studio.start_camera()
    assert _wait(lambda: ctx.camera.is_running)

    assert w.close()                                       # triggers closeEvent -> cleanup
    assert not ctx.camera.is_running
    assert all(c.released >= 1 for c in FakeCap.instances)
    assert (ctx.runtime.path).exists()                     # runtime stats saved to tmp, not real reports/
    assert getattr(ctx.db._local, "connection", None) is None
    w.deleteLater()


def test_cleanup_twice_is_safe(ctx):
    w = MainWindow(ctx)
    w.cleanup()
    w.cleanup()
    w.deleteLater()


def test_screen_cleanup_exception_does_not_block_shutdown(ctx, monkeypatch):
    _stub_models(ctx, monkeypatch)
    w = MainWindow(ctx)
    w.studio.set_language("isl")
    w.studio.start_camera()
    assert _wait(lambda: ctx.camera.is_running)

    def boom():
        raise RuntimeError("page cleanup failed")
    w.studio.cleanup = boom
    w.cleanup()                                            # must still release the camera
    assert not ctx.camera.is_running
    w.deleteLater()


def test_context_shutdown_releases_speech_engine(ctx):
    class Speech:
        shut = 0
        def shutdown(self): Speech.shut += 1
    ctx._speech = Speech()
    ctx.shutdown()
    assert Speech.shut == 1 and ctx._speech is None
    ctx.shutdown()                                         # idempotent
    assert Speech.shut == 1


# ---------------------------------------------------------------- app.py entry point
def test_visionsense_app_run_starts_shows_window_and_cleans_up(qapp, monkeypatch, tmp_path):
    """Drives VisionSenseApp.run() with a proxy QApplication whose exec() returns 0 immediately."""
    FakeCap.instances = []
    monkeypatch.setattr(cam.cv2, "VideoCapture", lambda i=0, b=None: FakeCap(i, b))
    monkeypatch.setattr(cam, "HandDetector", FakeDetector)
    monkeypatch.setattr(ConfigManager, "save_settings", lambda self: None)
    monkeypatch.setattr(ConfigManager, "save", lambda self: None)

    class ProxyApp:
        def __getattr__(self, name):
            return getattr(qapp, name)

        def exec(self):
            return 0

    monkeypatch.setattr(app_mod, "QApplication", lambda argv: ProxyApp())
    monkeypatch.setattr(app_mod, "DatabaseManager", lambda: DatabaseManager(str(tmp_path / "app.db")))
    real_ctx = app_mod.AppContext
    monkeypatch.setattr(app_mod, "AppContext", lambda config, db: real_ctx(
        config=config, db=db, models=ModelManager(tmp_path), runtime=RuntimeStats(tmp_path / "rt.json")))

    a = app_mod.VisionSenseApp(["visionsense"])
    assert a.run() == 0
    assert a.main_window is not None and a.main_window.isVisible()
    assert not a.ctx.camera.is_running
    assert getattr(a.db._local, "connection", None) is None
    a.main_window.hide()
    a.main_window.deleteLater()


def test_visionsense_app_run_returns_1_on_fatal_error_and_still_cleans_up(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(app_mod, "QApplication", lambda argv: qapp)

    def bad_db():
        raise RuntimeError("db unavailable")
    monkeypatch.setattr(app_mod, "DatabaseManager", bad_db)
    a = app_mod.VisionSenseApp(["visionsense"])
    assert a.run() == 1                                    # _cleanup with no window must not raise


def test_global_stylesheet_is_a_light_theme_without_blue():
    from visionsense.ui import theme

    css = theme.stylesheet()
    assert theme.BG in css and theme.PRIMARY in css and "primaryBtn" in css and "QComboBox" in css

    def is_blue(hex_color: str) -> bool:           # blue is the dominant channel by a clear margin
        r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
        return b > r + 25 and b > g + 10

    import re
    used = set(re.findall(r"#[0-9A-Fa-f]{6}", css)) | {theme.BG, theme.PANEL, theme.PRIMARY, theme.PRIMARY_2,
                                                        theme.ACCENT, theme.SUCCESS, theme.WARNING, theme.ERROR}
    assert not [c for c in used if is_blue(c)], [c for c in used if is_blue(c)]
    assert sum(int(theme.BG[i:i + 2], 16) for i in (1, 3, 5)) > 600        # light background


# ---------------------------------------------------------------- guidance banner / candidates
def test_banner_states_and_candidate_buttons(studio):
    from visionsense.recognition.sign_engine import AcceptedSign, SignFrameResult

    studio._recognising = True
    studio._update_banner(SignFrameResult(hand_present=True, status="Hand lost"), True)
    assert "signing" in studio.banner.text().lower()

    rejected = SignFrameResult(segment_done=True, top_candidates=[("Hello", 0.41), ("Thanks", 0.3), ("Alright", 0.1)])
    studio._update_banner(rejected, False)
    assert "not sure" in studio.banner.text().lower()
    studio._show_candidates(rejected.top_candidates)
    assert [b.property("word") for b in studio.cand_btns] == ["Hello", "Thanks", "Alright"]
    assert all("%" not in b.text() for b in studio.cand_btns)           # no accuracy numbers on screen

    studio.cand_btns[1].click()                                         # user corrects the word
    assert studio.builder.get_sentence() == "Thanks"
    assert not any(b.isVisibleTo(studio) for b in studio.cand_btns)

    studio._update_banner(SignFrameResult(accepted=AcceptedSign("Hello", 0.9, "dynamic")), False)
    assert "got it" in studio.banner.text().lower() and "hello" in studio.banner.text().lower()


def test_threshold_is_fixed_and_never_below_the_floor(studio, ctx):
    ctx.config.set("recognition.confidence_threshold", 0.2)
    assert studio._threshold() == 0.5
    ctx.config.set("recognition.confidence_threshold", 0.7)
    assert studio._threshold() == pytest.approx(0.7)
    ctx.config.set("recognition.confidence_threshold", 0.6)


# ---------------------------------------------------------------- ASL: spelling, character set, sentences
def test_asl_mode_builds_a_static_engine_and_spelling_controls(asl):
    assert asl.language() == "asl"
    assert asl.engine.static_active and not asl.engine.dynamic_active and not asl.engine.needs_pose
    assert asl.space_btn.isVisibleTo(asl) and asl.frame_btn.isVisibleTo(asl) and asl.charset_row.isVisibleTo(asl)


def test_asl_letters_are_spelled_without_spaces_with_space_undo_and_clear(asl):
    for ch in "AB":
        asl._accept(ch, 0.9, "static")
    assert asl.sentence.toPlainText() == "AB"
    asl._space()
    asl._accept("1", 0.9, "static")
    assert asl.sentence.toPlainText() == "AB 1"
    asl._space(); asl._space()                                # repeated spaces collapse
    assert asl.sentence.toPlainText() == "AB 1 "
    asl._undo()
    assert asl.sentence.toPlainText() == "AB 1"
    asl._undo(); asl._undo()
    assert asl.sentence.toPlainText() == "AB"
    asl._clear()
    assert asl.sentence.toPlainText() == "" and asl._spell == ""


def test_switching_language_clears_text_and_returns_to_word_mode(asl):
    asl._accept("A", 0.9, "static")
    asl.set_language("isl")
    assert asl.language() == "isl" and asl.sentence.toPlainText() == ""
    assert not asl.space_btn.isVisibleTo(asl) and not asl.charset_row.isVisibleTo(asl)
    asl._accept("Hello", 0.9, "dynamic")
    asl._accept("Alright", 0.9, "dynamic")
    assert asl.sentence.toPlainText() == "Hello Alright"     # words keep their spaces


def test_character_set_buttons_restrict_the_engine(asl):
    assert asl.charset_code() == "all" and asl.engine.allowed_signs is None
    asl.charset_btns["letters"].click()
    assert asl.engine.allowed_signs == {"A", "B"} and asl.charset_code() == "letters"
    asl.charset_btns["digits"].click()
    assert asl.engine.allowed_signs == {"1"}
    asl.set_charset("all")
    assert asl.engine.allowed_signs is None


def test_asl_word_suggestions_follow_the_word_being_spelled(asl):
    asl._suggester.add_words(["hello", "help"])
    for ch in "HEL":
        asl._accept(ch, 0.9, "static")
    shown = [b.text() for b in asl.sugg_btns if b.isVisibleTo(asl)]
    assert "hello" in shown and "help" in shown
    asl._space()
    assert not any(b.isVisibleTo(asl) for b in asl.sugg_btns)


def test_clicking_a_suggestion_replaces_only_the_current_word(asl):
    asl._suggester.add_words(["hello"])
    for ch in "HI":
        asl._accept(ch, 0.9, "static")
    asl._space()
    for ch in "HELLU":
        asl._accept(ch, 0.9, "static")
    asl._use_suggestion("hello")
    assert asl.sentence.toPlainText() == "HI HELLO "


def test_make_sentence_button_and_speak_use_the_framed_text(asl, monkeypatch):
    spoken = []
    monkeypatch.setattr(asl, "_speak", lambda t: spoken.append(t))
    asl._accept("I", 0.9, "static")
    asl._space()
    for ch in "AB":
        asl._accept(ch, 0.9, "static")
    asl.speak_btn.click()
    assert spoken[-1] == "I ab."                               # framed, not the raw capitals
    asl.frame_btn.click()
    assert asl.sentence.toPlainText() == "I ab."


def test_auto_space_adds_one_space_after_a_pause_but_not_before(asl):
    import time as _t

    asl._accept("A", 0.9, "static")
    asl._auto_space_tick(False)                                # pause just started
    assert asl.sentence.toPlainText() == "A"
    asl._no_hand_since = _t.monotonic() - 3.0                  # hand has been away 3 s
    asl._last_letter_at = _t.monotonic() - 5.0
    asl._auto_space_tick(False)
    asl._auto_space_tick(False)                                # second call must not add another
    assert asl.sentence.toPlainText() == "A "
    asl.auto_space.setChecked(False)
    asl._accept("B", 0.9, "static")
    asl._no_hand_since = _t.monotonic() - 3.0
    asl._last_letter_at = _t.monotonic() - 5.0
    asl._auto_space_tick(False)
    assert asl.sentence.toPlainText() == "A B"
