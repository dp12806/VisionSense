"""Offline text-to-speech with ``pyttsx3``.

One dedicated worker thread creates and owns the pyttsx3 engine (SAPI5 / COM
engines must be used from the thread that created them).  A **fresh engine is
created for every utterance and discarded afterwards**: on Windows a reused
pyttsx3/SAPI5 engine speaks the first phrase and then silently returns from
``runAndWait()`` without producing sound.  Requests are queued;
:meth:`TextToSpeech.stop` interrupts the utterance in progress and clears the
queue.  If pyttsx3 cannot start (no driver / no audio device) the object stays
usable and ``available`` is ``False`` - speech calls simply do nothing.
"""

from __future__ import annotations

import gc
import queue
import threading
from typing import Any, Dict, List, Optional

from visionsense.utils.logger import get_logger

logger = get_logger(__name__)

_STOP = object()


class TextToSpeech:
    """Non-blocking offline speech synthesis.

    Args:
        rate: Words per minute (pyttsx3 default is ~200).
        volume: ``0.0``-``1.0``.
        voice_id: Voice identifier from :meth:`get_voices` (``""`` = default).
        engine_factory: Injectable engine constructor (tests); defaults to ``pyttsx3.init``.
    """

    def __init__(
        self,
        rate: Optional[int] = None,
        volume: Optional[float] = None,
        voice_id: str = "",
        engine_factory=None,
    ) -> None:
        self._rate = rate
        self._volume = volume
        self._voice_id = voice_id
        self._factory = engine_factory
        self._queue: "queue.Queue[Any]" = queue.Queue()
        self._ready = threading.Event()
        self._available = False
        self._speaking = False
        self._voices: List[Dict[str, str]] = []
        self._engine: Any = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="tts", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=8.0)

    # -- properties -----------------------------------------------------
    @property
    def available(self) -> bool:
        return self._available

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    # -- worker ---------------------------------------------------------
    def _run(self) -> None:
        try:
            engine = self._new_engine()
            self._voices = [{"id": v.id, "name": v.name} for v in (engine.getProperty("voices") or [])]
            self._available = True
            self._discard(engine)
        except Exception as exc:  # noqa: BLE001
            logger.warning("TTS unavailable: %s", exc)
            self._ready.set()
            return
        self._ready.set()
        while True:
            item = self._queue.get()
            if item is _STOP:
                break
            engine = None
            try:
                engine = self._new_engine()
                self._engine = engine
                self._apply_settings(engine)
                self._speaking = True
                engine.say(item)
                engine.runAndWait()
            except Exception as exc:  # noqa: BLE001
                logger.error("TTS error: %s", exc)
            finally:
                self._speaking = False
                self._engine = None
                self._discard(engine)

    def _new_engine(self) -> Any:
        if self._factory is not None:
            return self._factory()
        import pyttsx3

        return pyttsx3.init()

    @staticmethod
    def _discard(engine: Any) -> None:
        """Drop the engine so the next utterance gets a new one (see module docstring)."""
        if engine is None:
            return
        try:
            engine.stop()
        except Exception:  # noqa: BLE001
            pass
        del engine
        gc.collect()

    def _apply_settings(self, engine: Any) -> None:
        with self._lock:
            rate, volume, voice = self._rate, self._volume, self._voice_id
        if rate is not None:
            engine.setProperty("rate", int(rate))
        if volume is not None:
            engine.setProperty("volume", max(0.0, min(1.0, float(volume))))
        if voice:
            engine.setProperty("voice", voice)

    # -- API ------------------------------------------------------------
    def speak(self, text: str) -> None:
        """Queue *text* for speech (ignored when empty or unavailable)."""
        text = (text or "").strip()
        if text and self._available:
            self._queue.put(text)

    speak_word = speak
    speak_sentence = speak

    def stop(self) -> None:
        """Interrupt current speech and drop anything still queued."""
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        engine = self._engine
        if self._available and self._speaking and engine is not None:
            try:
                engine.stop()
            except Exception as exc:  # noqa: BLE001
                logger.error("TTS stop failed: %s", exc)

    def set_rate(self, rate: int) -> None:
        if not 50 <= int(rate) <= 400:
            raise ValueError("rate must be between 50 and 400 words per minute")
        with self._lock:
            self._rate = int(rate)

    def set_volume(self, volume: float) -> None:
        if not 0.0 <= float(volume) <= 1.0:
            raise ValueError("volume must be between 0.0 and 1.0")
        with self._lock:
            self._volume = float(volume)

    def set_voice(self, voice_id: str) -> None:
        with self._lock:
            self._voice_id = voice_id

    def get_voices(self) -> List[Dict[str, str]]:
        """Installed voices as ``[{"id", "name"}, ...]`` (empty if unavailable)."""
        return list(self._voices)

    def shutdown(self) -> None:
        """Stop speaking and end the worker thread."""
        self.stop()
        self._queue.put(_STOP)
        self._thread.join(timeout=2.0)
