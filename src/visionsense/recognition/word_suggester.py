"""Turn fingerspelled letters into words and sentences (ASL mode).

Single-frame fingerspelling confuses look-alike handshapes (R/U, M/N, V/W, S/A/T, O/0 ...).  A short word
list lets the studio

* **suggest** completions for the word being spelled (``HEL`` -> hello, help, held ...),
* **correct** a finished word that is one look-alike mistake away (``HELLU`` -> hello), and
* **frame** the spelled text as a sentence (capital first letter, standalone "I", final full stop).

It is deliberately small, offline and transparent: no language model, just a ranked word list
(``data/annotations/common_words.txt``, most frequent first) and a weighted edit distance in which a
look-alike substitution is cheap.  It never invents text the user did not spell: every suggestion is a
word from the list and is only applied when the user clicks it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WORDS = PROJECT_ROOT / "data" / "annotations" / "common_words.txt"

#: Handshapes the single-frame model confuses (measured on held-out signers and on a real webcam).
LOOK_ALIKES = [("R", "U"), ("M", "N"), ("E", "M"), ("E", "N"), ("V", "W"), ("S", "A"), ("A", "T"), ("S", "T"),
               ("K", "V"), ("O", "0"), ("D", "0"), ("F", "9"), ("W", "6"), ("I", "J"), ("G", "H"), ("P", "Q"),
               ("X", "Z"), ("C", "O"), ("B", "4")]
_CHEAP: Dict[tuple, float] = {}
for _a, _b in LOOK_ALIKES:
    _CHEAP[(_a, _b)] = _CHEAP[(_b, _a)] = 0.35


def _sub_cost(a: str, b: str) -> float:
    return 0.0 if a == b else _CHEAP.get((a, b), 1.0)


def weighted_distance(a: str, b: str) -> float:
    """Levenshtein distance (case-insensitive) where look-alike substitutions cost 0.35 instead of 1."""
    a, b = a.upper(), b.upper()
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [float(i)]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + _sub_cost(ca, cb)))
        prev = cur
    return prev[-1]


class WordSuggester:
    """Prefix + look-alike-aware suggestions from a ranked word list."""

    def __init__(self, words: Optional[Iterable[str]] = None, path: Optional[Path] = None) -> None:
        if words is None:
            words = self._read(path or DEFAULT_WORDS)
        seen: Dict[str, int] = {}
        for w in words:
            w = w.strip().lower()
            if w and w.isalpha() and w not in seen:
                seen[w] = len(seen)
        self._rank: Dict[str, int] = seen
        self._words: List[str] = list(seen)

    @staticmethod
    def _read(path: Path) -> List[str]:
        try:
            return path.read_text(encoding="utf-8").split()
        except OSError:
            return []

    def __len__(self) -> int:
        return len(self._words)

    def __contains__(self, word: str) -> bool:
        return word.strip().lower() in self._rank

    def add_words(self, words: Sequence[str]) -> None:
        """Append words (lowest rank) - e.g. the sign vocabulary - if not already present."""
        for w in words:
            w = w.strip().lower()
            if w and w.isalpha() and w not in self._rank:
                self._rank[w] = len(self._rank)
                self._words.append(w)

    # ------------------------------------------------------------------
    def suggest(self, partial: str, k: int = 4) -> List[str]:
        """Up to *k* words for the letters spelled so far (prefix matches first, then look-alike matches)."""
        p = partial.strip().lower()
        if not p or not p.isalpha():
            return []
        out = [w for w in self._words if w.startswith(p) and w != p][:k]
        if len(out) < k:
            near = []
            for w in self._words:
                if w in out or len(w) < len(p):
                    continue
                d = weighted_distance(p, w[:len(p)])
                if d <= 0.8:
                    near.append((d, self._rank[w], w))
            out += [w for _, _, w in sorted(near)][:k - len(out)]
        if p in self._rank and p not in out:
            out.insert(0, p)                      # the word itself, if complete
        return out[:k]

    def correct(self, word: str) -> Optional[str]:
        """The listed word that is at most one look-alike-ish mistake away, or ``None``."""
        w = word.strip().lower()
        if not w or not w.isalpha() or w in self._rank or len(w) < 3:
            return None
        best = None
        for cand in self._words:
            if abs(len(cand) - len(w)) > 1:
                continue
            d = weighted_distance(w, cand)
            if d <= 1.0 and (best is None or (d, self._rank[cand]) < (best[0], best[1])):
                best = (d, self._rank[cand], cand)
        return best[2] if best else None


def frame_sentence(text: str) -> str:
    """Spelled text -> a sentence: single spaces, lower case, capital first letter, standalone "I", final stop.

    Question and exclamation marks are kept when the user typed them; a sentence with no end mark gets a
    full stop.  Empty input stays empty.
    """
    words = re.sub(r"\s+", " ", text.strip()).split(" ")
    words = [w.lower() for w in words if w]
    if not words:
        return ""
    words = ["I" if w == "i" else w for w in words]
    sentence = " ".join(words)
    sentence = sentence[0].upper() + sentence[1:]
    return sentence if sentence[-1] in ".?!" else sentence + "."
