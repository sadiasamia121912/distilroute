"""The spell corrector fixes near-misses, leaves known words alone, and keeps the text's shape."""

from __future__ import annotations

from distilroute.spell import Corrector, osa

TRAIN = [
    "My card has not arrived yet",
    "How do I transfer money to my account?",
    "Why was my transfer declined?",
    "card card transfer",
]


def test_osa_counts_a_swap_as_one_edit():
    assert osa("tranfser", "transfer") == 1
    assert osa("card", "card") == 0
    assert osa("crad", "card") == 1
    assert osa("cardd", "card") == 1


def test_fixes_typos_and_keeps_case_and_punctuation():
    fix = Corrector(TRAIN)
    assert fix("My crad has not arived, Tranfser declined!") == (
        "My card has not arrived, Transfer declined!"
    )


def test_known_words_and_short_words_stay():
    fix = Corrector(TRAIN, known={"theft"})
    assert fix("theft") == "theft"  # a real word the train text never uses
    assert fix("my is ok") == "my is ok"  # under 3 letters, or no candidate
    assert fix("zzzzzz") == "zzzzzz"  # nothing within 2 edits


def test_short_words_get_one_edit_at_most():
    fix = Corrector(TRAIN)
    assert fix("hw") == "hw"  # too short to touch
    assert fix("cxrx") == "cxrx"  # 2 edits from "card": too far for a 4-letter word


def test_shipped_vocabulary_matches_the_train_text():
    """`distilroute/spell_vocab.json` is what `python -m distilroute.spell` builds."""
    import json

    import pytest

    from distilroute import spell
    from distilroute.data import RAW

    if not any(RAW.glob("train*")):
        pytest.skip("no data/raw: run scripts/download_data.py")
    assert json.loads(spell.VOCAB.read_text(encoding="utf-8")) == spell.train_counts()
