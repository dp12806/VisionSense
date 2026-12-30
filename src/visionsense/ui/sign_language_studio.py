"""Sign Language Detector - the one and only screen of VisionSense.

Layout: a language drop-down on top; the camera and one status banner on the left; the detected sign, the
text being built, suggestions and the speak button on the right.

* **Alphabet & Numbers** (fingerspelling): static hand-landmark model; letters and digits are
  *spelled* into the text (auto-space after a pause, word suggestions, "Frame sentence").
* **Words & Gestures**: dynamic hand-sequence model; each recognised sign is appended.

Each language has its own model and engine.  Only signs a trained model knows can be recognised, and only
after the reliability checks in :class:`SignRecognitionEngine` pass; the page never claims full translation.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QHBoxLayout, QLabel, QTextEdit, QVBoxLayout, QWidget,
)

from visionsense.recognition.sentence_builder import SentenceBuilder
from visionsense.recognition.sign_engine import SignRecognitionEngine
from visionsense.recognition.word_suggester import WordSuggester, frame_sentence
from visionsense.ui.common import (
    BORDER, ERROR, MUTED, PANEL_2, PRIMARY, READY_BG, SUCCESS, TEXT, WARN_BG, WARNING,
    VideoLabel, button, card, hrow,
)
from visionsense.ui.context import AppContext
from visionsense.utils.logger import get_logger
from visionsense.vision.camera_manager import FrameResult

logger = get_logger(__name__)

#: Fixed recognition threshold floor (the old slider is gone; the config value is clamped to this).
MIN_THRESHOLD = 0.5


class SignLanguageStudioPage(QWidget):
    """The whole application screen."""

    #: ASL only: restricting the set removes look-alikes (6 / W, 2 / V / K, 0 / O ...).
    CHARSETS = (("all", "Letters + numbers"), ("letters", "Letters"), ("digits", "Numbers"))

    #: (code, label) - add a language here and in ``_build_engine``.
    LANGUAGES = (("asl", "Alphabet & Numbers"),
                 ("isl", "Words & Gestures"))

    IDLE_HINT = {"asl": "Show a letter or number and hold it still for a second",
                 "isl": "Raise your hands and sign a word, then lower them"}

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.builder = SentenceBuilder()
        self.engine: Optional[SignRecognitionEngine] = None
        self._worker = None
        self._recognising = False
        self._programmatic = False
        self._spell = ""                      # ASL: letters / digits typed so far
        self._suggester = WordSuggester()
        self._last_letter_at = 0.0            # ASL auto-space: time of the last accepted letter
        self._no_hand_since: Optional[float] = None
        self._clear_msg = QTimer(self)
        self._clear_msg.setSingleShot(True)
        self._clear_msg.timeout.connect(lambda: self.message_lbl.setText(""))
        self._banner_timer = QTimer(self)
        self._banner_timer.setSingleShot(True)
        self._banner_timer.timeout.connect(self._banner_idle)
        self._build()
        saved = str(self.ctx.config.get("ui.language", "asl") or "asl")
        self.lang.blockSignals(True)
        self.lang.setCurrentIndex(max(self.lang.findData(saved), 0))
        self.lang.blockSignals(False)
        self._apply_language_ui()
        self._build_engine()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        # --- top bar: title + language -----------------------------------
        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        t = QLabel("VisionSense")
        t.setObjectName("appTitle")
        s = QLabel("Sign language detector")
        s.setObjectName("appSub")
        title_box.addWidget(t)
        title_box.addWidget(s)
        top.addLayout(title_box)
        top.addStretch()
        lbl = QLabel("Language")
        lbl.setObjectName("appSub")
        top.addWidget(lbl)
        self.lang = QComboBox()
        for code, label in self.LANGUAGES:
            self.lang.addItem(label, code)
        self.lang.setMinimumWidth(380)
        self.lang.currentIndexChanged.connect(self._language_changed)
        top.addWidget(self.lang)
        root.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(18)
        root.addLayout(body, 1)

        # --- left: camera ----------------------------------------------------
        left = QVBoxLayout()
        left.setSpacing(12)
        self.video = VideoLabel("Press  Start camera  to begin")
        left.addWidget(self.video, 1)
        self.banner = QLabel("")
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setWordWrap(True)
        self.banner.setMinimumHeight(60)
        left.addWidget(self.banner)
        self.start_btn = button("Start camera")
        self.start_btn.setMinimumHeight(52)
        self.stop_btn = button("Stop camera", "secondary")
        self.stop_btn.setMinimumHeight(52)
        self.stop_btn.setVisible(False)
        self.start_btn.clicked.connect(self.start_camera)
        self.stop_btn.clicked.connect(self.stop_camera)
        left.addLayout(hrow(self.start_btn, self.stop_btn))
        body.addLayout(left, 5)

        # --- right: result + text -------------------------------------------
        right = QVBoxLayout()
        right.setSpacing(14)

        det, dl = card("Detected")
        self.pred_lbl = QLabel("-")
        self.pred_lbl.setObjectName("bigSign")
        self.pred_lbl.setAlignment(Qt.AlignCenter)
        self.pred_sub = QLabel("")
        self.pred_sub.setObjectName("hint")
        self.pred_sub.setAlignment(Qt.AlignCenter)
        self.message_lbl = QLabel("")
        self.message_lbl.setStyleSheet(f"color:{WARNING};font-weight:bold;")
        self.message_lbl.setAlignment(Qt.AlignCenter)
        self.message_lbl.setWordWrap(True)
        for w in (self.pred_lbl, self.pred_sub, self.message_lbl):
            dl.addWidget(w)
        self.cand_hint = QLabel("Not what you signed? Tap the right one:")
        self.cand_hint.setObjectName("hint")
        dl.addWidget(self.cand_hint)
        self.cand_btns = [button("", "chip") for _ in range(3)]
        for b in self.cand_btns:
            b.clicked.connect(lambda _=False, bb=b: self._add_candidate(bb.property("word")))
        dl.addLayout(hrow(*self.cand_btns, None))
        self._show_candidates([])
        right.addWidget(det)

        # ASL: letters / numbers switch
        self.charset_row = QWidget()
        cs = QHBoxLayout(self.charset_row)
        cs.setContentsMargins(0, 0, 0, 0)
        cap = QLabel("Show me")
        cap.setObjectName("appSub")
        cs.addWidget(cap)
        self._charset_group = QButtonGroup(self)
        self._charset_group.setExclusive(True)
        self.charset_btns: Dict[str, object] = {}
        for code, label in self.CHARSETS:
            b = button(label, "seg")
            self._charset_group.addButton(b)
            self.charset_btns[code] = b
            cs.addWidget(b)
        self.charset_btns["all"].setChecked(True)
        self._charset_group.buttonClicked.connect(lambda _b: self._apply_charset())
        cs.addStretch()
        right.addWidget(self.charset_row)

        txt, tl = card("Your text")
        self.sentence = QTextEdit()
        self.sentence.setPlaceholderText("Recognised signs appear here. You can also type to correct them.")
        self.sentence.setMinimumHeight(110)
        self.sentence.textChanged.connect(self._text_edited)
        tl.addWidget(self.sentence, 1)

        # ASL helpers: suggestions, space, frame
        self.asl_tools = QWidget()
        al = QVBoxLayout(self.asl_tools)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(8)
        self.sugg_lbl = QLabel("Word suggestions:")
        self.sugg_lbl.setObjectName("hint")
        al.addWidget(self.sugg_lbl)
        self.sugg_btns = [button("", "chip") for _ in range(4)]
        for b in self.sugg_btns:
            b.clicked.connect(lambda _=False, bb=b: self._use_suggestion(bb.property("word")))
        al.addLayout(hrow(*self.sugg_btns, None))
        self.auto_space = QCheckBox("Add a space automatically when I lower my hand")
        self.auto_space.setChecked(True)
        al.addWidget(self.auto_space)
        self.asl_tools.setVisible(False)
        tl.addWidget(self.asl_tools)

        self.space_btn = button("Space", "secondary")
        self.undo_btn = button("Undo", "secondary")
        self.clear_btn = button("Clear", "secondary")
        self.frame_btn = button("Make sentence", "secondary")
        self.space_btn.clicked.connect(self._space)
        self.undo_btn.clicked.connect(self._undo)
        self.clear_btn.clicked.connect(self._clear)
        self.frame_btn.clicked.connect(self._frame)
        tl.addLayout(hrow(self.space_btn, self.undo_btn, self.clear_btn, self.frame_btn))
        right.addWidget(txt, 1)

        self.speak_btn = button("Speak")
        self.speak_btn.setMinimumHeight(52)
        self.stop_speech_btn = button("Stop", "secondary")
        self.stop_speech_btn.setMinimumHeight(52)
        self.speak_btn.clicked.connect(lambda: self._speak(
            frame_sentence(self._spell) if self.language() == "asl" else self.builder.get_sentence()))
        self.stop_speech_btn.clicked.connect(lambda: self.ctx.speech.stop())
        right.addLayout(hrow(self.speak_btn, self.stop_speech_btn))
        self.auto_speak = QCheckBox("Say each sign out loud as it is recognised")
        right.addWidget(self.auto_speak)
        body.addLayout(right, 4)

    # ------------------------------------------------------------------
    # Language / models
    # ------------------------------------------------------------------
    def language(self) -> str:
        return str(self.lang.currentData() or "asl")

    def set_language(self, code: str) -> None:
        """Select a language programmatically; rebuilds the engine if it changed."""
        i = self.lang.findData(code)
        if i >= 0 and i != self.lang.currentIndex():
            self.lang.setCurrentIndex(i)          # triggers _language_changed
        else:
            self._build_engine()

    def _threshold(self) -> float:
        return max(MIN_THRESHOLD, float(self.ctx.config.get("recognition.confidence_threshold", 0.6)))

    def _engine_kwargs(self) -> dict:
        c = self.ctx.config
        return dict(
            confidence_threshold=self._threshold(),
            stability_frames=int(c.get("recognition.stability_frames", 8)),
            suppression_time=float(c.get("recognition.duplicate_suppression_time", 2.0)),
            end_gap=float(c.get("recognition.segment_end_gap", 0.6)),
            max_seconds=float(c.get("recognition.segment_max_seconds", 5.0)),
        )

    def _build_engine(self) -> None:
        mm, c = self.ctx.models, self.ctx.config
        if self.language() == "asl":
            asl = mm.load("asl")
            types: Dict[str, str] = {v["name"]: "static" for v in mm.vocabulary("asl")}
            if asl is not None and not types:
                types = {n: "static" for n in asl.get_classes()}
            kw = self._engine_kwargs()
            kw["suppression_time"] = 0.8        # fingerspelling repeats letters (LL, EE): shorter than for words
            self.engine = SignRecognitionEngine(asl, None, types, **kw)
            self._apply_charset()
            usable = self.engine.static_active
            missing = ("The Alphabet & Numbers model is missing. Run  python scripts/train_asl.py  "
                       "(see the README).")
        else:
            static, dynamic = mm.load("static"), mm.load("dynamic")
            types = {v["name"]: v["type"] for v in mm.vocabulary()}
            self.engine = SignRecognitionEngine(
                static, dynamic, types,
                seq_len=int(c.get("recognition.sequence_length", 30)) if dynamic is None else None,
                **self._engine_kwargs(),
            )
            usable = self.engine.static_active or self.engine.dynamic_active
            missing = ("The Words & Gestures model is missing. Run  python scripts/train_models.py  "
                       "(see the README).")
        self._model_ok = bool(usable)
        self.start_btn.setEnabled(bool(usable))
        if usable:
            self._banner_idle_text()
        else:
            self._set_banner(missing, "bad")
        if self.ctx.main_window is not None:
            self.ctx.main_window.refresh_model_status()

    def _apply_charset(self) -> None:
        """Mask the ASL classes the engine may output (letters / digits / both)."""
        if self.engine is None:
            return
        mode = self.charset_code()
        names = (self.engine.static_model.get_classes() if self.engine.static_model is not None else [])
        self.engine.allowed_signs = (
            {n for n in names if n.isalpha()} if mode == "letters"
            else {n for n in names if n.isdigit()} if mode == "digits" else None)

    def charset_code(self) -> str:
        for code, b in self.charset_btns.items():
            if b.isChecked():
                return code
        return "all"

    def set_charset(self, code: str) -> None:
        if code in self.charset_btns:
            self.charset_btns[code].setChecked(True)
            self._apply_charset()

    def _apply_language_ui(self) -> None:
        asl = self.language() == "asl"
        self.charset_row.setVisible(asl)
        self.asl_tools.setVisible(asl)
        self.space_btn.setVisible(asl)
        self.frame_btn.setVisible(asl)
        self.pred_lbl.setText("-")
        self.pred_sub.setText("")
        self._show_candidates([])
        self._show_suggestions()

    def _language_changed(self, _index: int = 0) -> None:
        """Switch language: own engine and text mode; the camera restarts only if it was on."""
        was_running = self._worker is not None
        if was_running:
            self.stop_camera()
        self._spell = ""
        self.builder.clear()
        self._refresh_sentence()
        self._apply_language_ui()
        self._build_engine()
        try:
            self.ctx.config.set("ui.language", self.language())
        except Exception:  # noqa: BLE001 - remembering the choice is a convenience only
            logger.debug("could not remember the language choice", exc_info=True)
        if was_running:
            self.start_camera()

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------
    def start_camera(self) -> None:
        if self._worker is not None or not getattr(self, "_model_ok", False):
            return
        self._build_engine()
        self.video.clear_video("Opening the camera...")
        w = self.ctx.camera.acquire("sign", on_forced_release=self._after_release,
                                   with_pose=bool(self.engine and self.engine.needs_pose),
                                   **self.ctx.camera_kwargs(2))
        self._worker = w
        w.result_ready.connect(self._on_frame)
        w.error_occurred.connect(self._on_error)
        w.camera_lost.connect(self._on_error)
        self.start_btn.setVisible(False)
        self.stop_btn.setVisible(True)
        if self.ctx.main_window is not None:
            self.ctx.main_window.set_camera_status(True, "sign")
        self.start_recognition()               # one click: camera + recognition together

    def stop_camera(self) -> None:
        self._recognising = False
        if self.engine:
            self.engine.reset()
        self.ctx.camera.release("sign")
        self._after_release()

    def _after_release(self) -> None:
        self._worker = None
        self._recognising = False
        self.start_btn.setVisible(True)
        self.stop_btn.setVisible(False)
        self.video.clear_video("Camera is off.  Press  Start camera  to begin")
        self._banner_idle_text()
        if self.ctx.main_window is not None:
            self.ctx.main_window.set_camera_status(self.ctx.camera.is_running, self.ctx.camera.owner or "")

    def _on_error(self, msg: str) -> None:
        self.ctx.camera.release("sign")
        self._after_release()
        self.video.clear_video(msg)
        self._set_banner("Could not use the camera - is another program using it?", "bad")

    def start_recognition(self) -> None:
        if self.engine is None:
            return
        self.engine.reset()
        self._recognising = True
        self._banner_idle()

    # ------------------------------------------------------------------
    def _on_frame(self, fr: FrameResult) -> None:
        try:
            self.ctx.runtime.frame("sign", fr.fps, fr.latency_ms)
            self.video.show_image(fr.image)
            if self._recognising and self.engine is not None:
                res = self.engine.process(fr.hands, fr.timestamp, fr.pose, fr.pose_found)
                self._update_banner(res, bool(fr.hands))
                self._auto_space_tick(bool(fr.hands))
                if res.segment_done and res.top_candidates:
                    self._show_candidates(res.top_candidates)
                if res.live_label and not res.accepted:
                    self.pred_sub.setText(f"seeing: {res.live_label}")
                elif not fr.hands:
                    self.pred_sub.setText("")
                if res.message:
                    self.ctx.runtime.event("sign", "rejected")
                if res.status.startswith("Duplicate"):
                    self.ctx.runtime.event("sign", "duplicate")
                if res.accepted:
                    a = res.accepted
                    self._accept(a.word, a.confidence, a.source)
        except Exception:  # noqa: BLE001
            logger.exception("sign frame handling failed")
        finally:
            if self._worker is not None:
                self._worker.ack()

    # ------------------------------------------------------------------
    # Guidance banner / candidates
    # ------------------------------------------------------------------
    _BANNER = {"off": (MUTED, PANEL_2, BORDER), "ready": (TEXT, READY_BG, PRIMARY),
               "sign": ("#FFFFFF", SUCCESS, SUCCESS), "ok": ("#FFFFFF", SUCCESS, SUCCESS),
               "bad": ("#FFFFFF", ERROR, ERROR), "warn": ("#7A4B00", WARN_BG, WARNING)}

    def _set_banner(self, text: str, kind: str) -> None:
        fg, bg, border = self._BANNER[kind]
        self.banner.setText(text)
        self.banner.setStyleSheet(
            f"color:{fg};background:{bg};border:1px solid {border};font-size:19px;font-weight:700;"
            "border-radius:14px;padding:10px;")

    def _banner_idle_text(self) -> None:
        if getattr(self, "_model_ok", False):
            self._set_banner("Press Start camera, then show your hand", "off")

    def _banner_idle(self) -> None:
        if self._recognising:
            self._set_banner(self.IDLE_HINT[self.language()], "ready")

    def _update_banner(self, res, has_hand: bool) -> None:
        if res.accepted:
            self._set_banner(f"Got it:  {res.accepted.word}", "ok")
            self._banner_timer.start(2200)
        elif res.status.startswith("Duplicate"):
            self._set_banner("Same sign again - lower your hand, then repeat", "warn")
            self._banner_timer.start(2200)
        elif res.segment_done:
            self._set_banner("Not sure which sign that was - try again, a little slower", "warn")
            self._banner_timer.start(3500)
        elif res.status.startswith("Body not visible"):
            self._set_banner("Sit back a little so your shoulders are in view", "warn")
            self._banner_timer.start(3000)
        elif has_hand and not self._banner_timer.isActive():
            self._set_banner("Looking...  hold the sign steady" if self.language() == "asl"
                             else "Signing...  lower your hands when you finish", "sign")
        elif not has_hand and not self._banner_timer.isActive():
            self._banner_idle()

    def _show_candidates(self, cands) -> None:
        for b, (word, _conf) in zip(self.cand_btns, list(cands) + [("", 0.0)] * 3):
            b.setVisible(bool(word))
            b.setText(word)
            b.setProperty("word", word)
        self.cand_hint.setVisible(bool(cands))

    def _add_candidate(self, word) -> None:
        if word:
            self._accept(str(word), 1.0, "manual")
            self._show_candidates([])

    def _flash(self, text: str, ms: int = 2500) -> None:
        self.message_lbl.setText(text)
        self._clear_msg.start(ms)

    def _accept(self, word: str, conf: float, source: str) -> None:
        if self.language() == "asl":
            self._spell += word                  # spell letters / digits into one text
            self.builder.set_text(self._spell.strip())
            self._last_letter_at = time.monotonic()
        else:
            self.builder.append_word(word)
        self._refresh_sentence()
        self.pred_lbl.setText(word)
        self.pred_sub.setText("")
        self.message_lbl.setText("")
        self.ctx.runtime.event("sign", "accepted", conf)
        try:
            self.ctx.db.add_recognition_record(source, word, conf)
        except Exception:  # noqa: BLE001
            logger.exception("could not store recognition record")
        if self.auto_speak.isChecked():
            self._speak(word)

    # ------------------------------------------------------------------
    # Text
    # ------------------------------------------------------------------
    def _refresh_sentence(self) -> None:
        self._programmatic = True
        self.sentence.setPlainText(self._spell if self.language() == "asl" else self.builder.get_sentence())
        self._programmatic = False
        self._show_suggestions()

    def _text_edited(self) -> None:
        if not self._programmatic:
            if self.language() == "asl":
                self._spell = self.sentence.toPlainText()
            self.builder.set_text(self.sentence.toPlainText().strip())
            self._show_suggestions()

    def _current_partial(self) -> str:
        """The word being spelled (text after the last space); empty when the text ends with a space."""
        return "" if (not self._spell or self._spell.endswith(" ")) else self._spell.split(" ")[-1]

    def _show_suggestions(self) -> None:
        words: list = []
        if self.language() == "asl":
            part = self._current_partial()
            if part:
                words = self._suggester.suggest(part, 4)
                fix = self._suggester.correct(part)
                if fix and fix not in words:
                    words = [fix] + words[:3]
        for b, w in zip(self.sugg_btns, words + [""] * 4):
            b.setVisible(bool(w))
            b.setText(w)
            b.setProperty("word", w)
        self.sugg_lbl.setVisible(bool(words))

    def _use_suggestion(self, word) -> None:
        if not word:
            return
        head = self._spell.rsplit(" ", 1)[0] + " " if " " in self._spell else ""
        self._spell = f"{head}{str(word).upper()} "
        self.builder.set_text(self._spell.strip())
        self._refresh_sentence()

    def _frame(self) -> None:
        """Rewrite the spelled text as a sentence (also stored in the sentence builder)."""
        framed = frame_sentence(self._spell)
        self._spell = framed
        self.builder.set_text(framed)
        self._refresh_sentence()

    def _auto_space_tick(self, has_hand: bool) -> None:
        """Add one space after the hand has been out of view for 2 s (ASL spelling)."""
        if self.language() != "asl" or not self.auto_space.isChecked():
            return
        now = time.monotonic()
        if has_hand:
            self._no_hand_since = None
            return
        if self._no_hand_since is None:
            self._no_hand_since = now
        elif (now - self._no_hand_since >= 2.0 and self._spell and not self._spell.endswith(" ")
              and self._last_letter_at and self._last_letter_at < self._no_hand_since):
            self._space()

    def _space(self) -> None:
        if self._spell and not self._spell.endswith(" "):
            self._spell += " "
            self._refresh_sentence()

    def _undo(self) -> None:
        if self.language() == "asl":
            self._spell = self._spell[:-1]
            self.builder.set_text(self._spell.strip())
        else:
            self.builder.undo()
        self._refresh_sentence()

    def _clear(self) -> None:
        self._spell = ""
        self.builder.clear()
        self._refresh_sentence()
        self.pred_lbl.setText("-")

    def _speak(self, text: str) -> None:
        if not text:
            return
        sp = self.ctx.speech
        if not sp.available:
            self._flash("Speech is not available on this computer.")
            return
        sp.speak(text)

    # ------------------------------------------------------------------
    def on_page_leave(self) -> None:
        if self._worker is not None:
            self.stop_camera()
        self.ctx.speech.stop() if self.ctx._speech is not None else None

    def cleanup(self) -> None:
        self.on_page_leave()
