"""
Sentence builder module for VisionSense.

Accumulates individually recognised words into sentences, provides
editing and undo capabilities, and persists translations to the
database.
"""

import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class SentenceBuilder:
    """Incrementally build sentences from recognised sign-language words.

    Each word is timestamped when appended, and a full edit history is
    maintained for review or debugging.

    Example::

        builder = SentenceBuilder()
        builder.append_word("hello")
        builder.append_word("world")
        print(builder.get_sentence())  # "hello world"
    """

    def __init__(self) -> None:
        """Initialise an empty sentence builder."""
        self._words: List[str] = []
        self._history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Word manipulation
    # ------------------------------------------------------------------

    def append_word(self, word: str) -> None:
        """Append a recognised word to the current sentence.

        Args:
            word: The word to add.  Leading/trailing whitespace is
                stripped automatically.
        """
        clean = word.strip()
        if not clean:
            logger.warning("Ignoring empty word.")
            return

        self._words.append(clean)
        self._history.append(
            {
                "action": "append",
                "word": clean,
                "timestamp": time.time(),
                "index": len(self._words) - 1,
            }
        )
        logger.debug("Appended word '%s' (total: %d)", clean, len(self._words))

    def undo(self) -> Optional[str]:
        """Remove and return the last word added.

        Returns:
            The removed word, or ``None`` if the sentence is empty.
        """
        if not self._words:
            logger.warning("undo() called on empty sentence.")
            return None

        removed = self._words.pop()
        self._history.append(
            {
                "action": "undo",
                "word": removed,
                "timestamp": time.time(),
                "index": len(self._words),
            }
        )
        logger.debug("Undid word '%s' (remaining: %d)", removed, len(self._words))
        return removed

    def clear(self) -> None:
        """Remove all words from the current sentence."""
        count = len(self._words)
        self._words.clear()
        self._history.append(
            {
                "action": "clear",
                "word": None,
                "timestamp": time.time(),
                "words_cleared": count,
            }
        )
        logger.debug("Cleared %d words.", count)

    def edit_word(self, index: int, new_word: str) -> None:
        """Replace a word at a specific index.

        Args:
            index: Zero-based position of the word to replace.
            new_word: Replacement word string.

        Raises:
            IndexError: If *index* is out of range.
        """
        if index < 0 or index >= len(self._words):
            raise IndexError(
                f"Word index {index} out of range "
                f"(sentence has {len(self._words)} words)."
            )

        old_word = self._words[index]
        clean = new_word.strip()
        if not clean:
            logger.warning("Ignoring empty replacement word.")
            return

        self._words[index] = clean
        self._history.append(
            {
                "action": "edit",
                "index": index,
                "old_word": old_word,
                "new_word": clean,
                "timestamp": time.time(),
            }
        )
        logger.debug(
            "Edited word at index %d: '%s' -> '%s'", index, old_word, clean
        )

    def set_text(self, text: str) -> None:
        """Replace the whole sentence with manually corrected *text*.

        The words are re-split on whitespace and the edit is recorded in the
        history so it can be audited.  An unchanged text is a no-op.
        """
        words = text.split()
        if words == self._words:
            return
        self._history.append(
            {"action": "manual_edit", "old": list(self._words), "new": list(words),
             "timestamp": time.time()}
        )
        self._words = words

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_sentence(self) -> str:
        """Join all words with spaces into a single sentence string.

        Returns:
            The assembled sentence, or an empty string if no words
            have been added.
        """
        return " ".join(self._words)

    def get_words(self) -> List[str]:
        """Return a copy of the current word list.

        Returns:
            List of word strings in order.
        """
        return list(self._words)

    def get_history(self) -> List[Dict[str, Any]]:
        """Return the full timestamped action history.

        Each entry is a dict with at least ``action``, ``word``, and
        ``timestamp`` keys.

        Returns:
            List of history-entry dicts, oldest first.
        """
        return list(self._history)

    @property
    def word_count(self) -> int:
        """The number of words currently in the sentence."""
        return len(self._words)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_translation(self, db_manager: Any) -> bool:
        """Persist the current sentence to the database.

        Args:
            db_manager: A :class:`DatabaseManager` (uses ``add_translation_record``).

        Returns:
            ``True`` if the save succeeded, ``False`` otherwise.
        """
        sentence = self.get_sentence()
        if not sentence:
            logger.warning("Nothing to save — sentence is empty.")
            return False

        try:
            db_manager.add_translation_record(sentence, source_signs=self.get_words())
            logger.info("Translation saved: '%s'", sentence)
            return True
        except Exception as exc:
            logger.error("Failed to save translation: %s", exc)
            return False
