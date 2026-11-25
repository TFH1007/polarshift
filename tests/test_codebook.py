import re

import pandas as pd

from polarshift.annotate import PROMPT_VERSION, SYSTEM_PROMPT
from polarshift.codebook import (
    CODEBOOK_VERSION,
    FAMILIES,
    GOODWILL_KEYS,
    INSULT_KEYS,
    LABEL_KEYS,
    LABELS,
    render_codebook,
)
from polarshift.scoring import score_replies

PARTISAN_WORDS = (
    "Republican",
    "Democrat",
    "leftist",
    "liberal",
    "conservative",
    "MAGA",
    "Blue wave",
)


def test_seven_labels_in_four_families():
    assert LABEL_KEYS == (
        "gives_reason",
        "qualified_claim",
        "genuine_question",
        "personal_insult",
        "contempt",
        "ingroup_signaling",
        "goodwill",
    )
    assert FAMILIES == ("reasoning", "insult", "team", "goodwill")
    assert {lbl.family for lbl in LABELS} == set(FAMILIES)


def test_family_membership():
    assert "personal_insult" in INSULT_KEYS and "contempt" in INSULT_KEYS
    assert "goodwill" in GOODWILL_KEYS


def test_codebook_version():
    assert CODEBOOK_VERSION == "3.1.0"


def test_render_has_four_groups_and_stance():
    text = render_codebook()
    for heading in ("REASONING", "INSULT", "TEAM SIGNALING", "GOODWILL", "STANCE"):
        assert f"## {heading}" in text
    assert sum(line.startswith("- ") for line in text.splitlines()) == len(LABELS) + 3


def test_prompt_rules():
    assert PROMPT_VERSION == "3.1.0"
    assert "Sarcasm and irony" in SYSTEM_PROMPT
    assert "Swearing alone is not an insult" in SYSTEM_PROMPT
    assert "Neutral jokes get no label." in SYSTEM_PROMPT
    assert "personal_insult" in SYSTEM_PROMPT and "contempt" in SYSTEM_PROMPT


def test_personal_insult_counts_as_insult():
    row = {
        "text": "x",
        "is_political": True,
        "ok": True,
        "stance": "disagree",
        **dict.fromkeys(LABEL_KEYS, 0),
        "personal_insult": 1,
    }
    assert bool(score_replies(pd.DataFrame([row]))["insults"].iloc[0])


def test_examples_are_side_neutral():
    pattern = re.compile("|".join(PARTISAN_WORDS), re.IGNORECASE)
    for lbl in LABELS:
        for example in (lbl.positive_example, lbl.negative_example):
            assert not pattern.search(example), f"{lbl.key}: {example}"
