"""Word suggestions, look-alike correction and sentence framing for ASL fingerspelling (pure logic)."""

from __future__ import annotations

import pytest

from visionsense.recognition.word_suggester import WordSuggester, frame_sentence, weighted_distance


@pytest.fixture(scope="module")
def sug():
    return WordSuggester(["the", "hello", "help", "held", "water", "watch", "thanks", "thank", "run", "bun", "i"])


def test_look_alike_substitutions_are_cheaper_than_other_mistakes():
    assert weighted_distance("RUN", "UUN") == pytest.approx(0.35)         # R/U confusion
    assert weighted_distance("RUN", "BUN") == pytest.approx(1.0)
    assert weighted_distance("hello", "HELLO") == 0.0                      # case-insensitive
    assert weighted_distance("W", "6") == pytest.approx(0.35)              # letter / digit pair


def test_prefix_suggestions_follow_list_order_and_exclude_nothing_valid(sug):
    assert sug.suggest("hel") == ["hello", "help", "held"]
    assert sug.suggest("wat") == ["water", "watch"]
    assert sug.suggest("") == [] and sug.suggest("12") == []


def test_complete_word_is_offered_first_and_look_alike_prefix_is_matched(sug):
    assert sug.suggest("help")[0] == "help"
    assert "run" in sug.suggest("uun") or "run" in sug.suggest("rum")      # U<->R and M<->N tolerance


def test_correction_only_for_near_misses_of_unknown_words(sug):
    assert sug.correct("HELLU") == "hello"            # one cheap substitution
    assert sug.correct("WATEP") == "water" or sug.correct("WATEP") is None
    assert sug.correct("HELLO") is None               # already a word
    assert sug.correct("XQ") is None                  # too short / nothing close
    assert sug.correct("ZZZZZZ") is None


def test_add_words_appends_without_duplicates(sug):
    s = WordSuggester(["a", "b"])
    s.add_words(["B", "alright", "ALRIGHT"])
    assert "alright" in s and len(s) == 3


def test_default_word_list_ships_with_the_project():
    s = WordSuggester()
    assert len(s) > 300 and "hello" in s and "thank" in s


@pytest.mark.parametrize("raw,framed", [
    ("i  am   happy", "I am happy."),
    ("how are you?", "How are you?"),
    ("HELLO WORLD", "Hello world."),
    ("  ", ""),
    ("good morning!", "Good morning!"),
])
def test_frame_sentence(raw, framed):
    assert frame_sentence(raw) == framed
