import pytest

from visionsense.recognition.sentence_builder import SentenceBuilder
from visionsense.storage.database import DatabaseManager


def test_append_undo_clear():
    s = SentenceBuilder()
    assert s.undo() is None and s.get_sentence() == ""
    for w in ("Hello", "  I ", "", "   ", "Thank you"):
        s.append_word(w)
    assert s.get_words() == ["Hello", "I", "Thank you"] and s.word_count == 3
    assert s.get_sentence() == "Hello I Thank you"
    assert s.undo() == "Thank you"
    s.clear()
    assert s.get_words() == []


def test_edit_word_and_manual_text_correction():
    s = SentenceBuilder()
    for w in ("Hello", "you"):
        s.append_word(w)
    s.edit_word(1, "everyone")
    assert s.get_sentence() == "Hello everyone"
    with pytest.raises(IndexError):
        s.edit_word(5, "x")
    s.set_text("Hello   there  friend")
    assert s.get_words() == ["Hello", "there", "friend"]
    assert s.get_history()[-1]["action"] == "manual_edit"
    n = len(s.get_history())
    s.set_text("Hello there friend")                # unchanged -> no new history entry
    assert len(s.get_history()) == n


def test_save_translation_to_database(tmp_path):
    db = DatabaseManager(str(tmp_path / "t.db"))
    s = SentenceBuilder()
    assert s.save_translation(db) is False          # empty
    s.append_word("Hello")
    s.append_word("you")
    assert s.save_translation(db) is True
    rec = db.get_recent_translation_records(1)[0]
    assert rec["sentence"] == "Hello you" and rec["source_signs"] == ["Hello", "you"]
    db.close()
