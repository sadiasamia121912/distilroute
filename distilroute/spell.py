"""A domain spell corrector for incoming messages: typos are the served model's weak spot.

WordPiece shatters a misspelt word ("trasnfer") into pieces the student never saw together, so
three typos cost the served MiniLM 30 pt (README finding 4). This puts the words back before
the student reads them, with no model and no extra dependency:

- the vocabulary is every word of the Banking77 *train* text with its count (text only, never a
  label, so it leaks nothing the student does not already train on), shipped as
  `distilroute/spell_vocab.json` so the service image needs no data (`python -m
  distilroute.spell` rebuilds it);
- real English words are left alone even when the train text never uses them ("theft",
  "circus"): every whole lowercase word in the served model's own WordPiece vocabulary
  (~21k) counts as known, so the check needs no dictionary download;
- a word of 3+ letters that is known to neither is replaced by the vocabulary word closest to it by
  optimal-string-alignment distance (a swap of two neighbouring letters counts as one edit),
  at most 1 edit for words up to 4 letters and 2 for longer ones; ties go to the more frequent
  word, and a word with no candidate is left alone;
- lookups use the SymSpell idea (index every vocabulary word by its deletions), so a message
  costs microseconds, not a scan of the vocabulary.

It knows nothing about how `distilroute.perturb` makes its typos (it does not assume the first
letter is right, for instance), so scoring it on those noisy copies is fair.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

WORD = re.compile(r"[A-Za-z]+")
MIN_LEN = 3


def _deletes(word: str, depth: int) -> set[str]:
    out, frontier = {word}, {word}
    for _ in range(depth):
        frontier = {w[:i] + w[i + 1 :] for w in frontier for i in range(len(w))}
        out |= frontier
    return out


def osa(a: str, b: str) -> int:
    """Optimal string alignment distance: insert, delete, substitute, swap neighbours."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


class Corrector:
    def __init__(self, texts: list[str], known: set[str] = frozenset(), max_edits: int = 2):
        self._setup(Counter(w.lower() for t in texts for w in WORD.findall(t)), known, max_edits)

    @classmethod
    def from_counts(cls, counts: dict[str, int], known: set[str] = frozenset(), max_edits: int = 2):
        self = cls.__new__(cls)
        self._setup(Counter(counts), known, max_edits)
        return self

    def _setup(self, counts: Counter, known: set[str], max_edits: int) -> None:
        self.counts = counts
        self.known = set(known) | set(self.counts)
        self.max_edits = max_edits
        self.index: dict[str, list[str]] = {}
        for w in self.counts:
            for d in _deletes(w, max_edits):
                self.index.setdefault(d, []).append(w)
        self.word = lru_cache(maxsize=50_000)(self._word)

    def _word(self, w: str) -> str:
        low = w.lower()
        if len(low) < MIN_LEN or low in self.known:
            return w
        limit = 1 if len(low) <= 4 else self.max_edits
        cands = {c for d in _deletes(low, limit) for c in self.index.get(d, ())}
        scored = [(osa(low, c), -self.counts[c], c) for c in cands]
        scored = [s for s in scored if s[0] <= limit]
        if not scored:
            return w
        best = min(scored)[2]
        return best.capitalize() if w[0].isupper() else best

    def __call__(self, text: str) -> str:
        return WORD.sub(lambda m: self.word(m.group()), text)


def tokenizer_words(model_dir: Path) -> set[str]:
    """Whole lowercase words of 3+ letters in a WordPiece tokenizer's vocabulary."""
    vocab = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    return {w for w in vocab if w.isalpha() and w.islower() and len(w) >= MIN_LEN}


VOCAB = Path(__file__).with_name("spell_vocab.json")


def train_counts() -> dict[str, int]:
    """Word -> count over the Banking77 train text (needs data/raw)."""
    from distilroute.data import load_split

    counts = Counter(w.lower() for t in load_split("train").text for w in WORD.findall(t))
    return dict(sorted(counts.items()))


def for_model(model_dir: Path) -> Corrector | None:
    """The corrector for a WordPiece student, or None for a model without a tokenizer (TF-IDF):
    without the tokenizer's word list it would "fix" real words the train text never uses."""
    if not (model_dir / "tokenizer.json").exists():
        return None
    return _cached(str(model_dir))


@lru_cache(maxsize=4)
def _cached(model_dir: str) -> Corrector:
    counts = json.loads(VOCAB.read_text(encoding="utf-8"))
    return Corrector.from_counts(counts, tokenizer_words(Path(model_dir)))


def banking77(model: str = "minilm_ft_oe_10k_teacher") -> Corrector:
    from distilroute.data import MODELS

    fix = for_model(MODELS / model)
    if fix is None:
        raise ValueError(f"{model} has no tokenizer.json: no spell corrector for it")
    return fix


if __name__ == "__main__":
    VOCAB.write_text(json.dumps(train_counts(), indent=0) + "\n", encoding="utf-8")
    print(f"-> {VOCAB} ({len(json.loads(VOCAB.read_text(encoding='utf-8'))):,} words)")
