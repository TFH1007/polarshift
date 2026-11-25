import json

import pandas as pd
import pytest

from polarshift.annotate import (
    SYSTEM_PROMPT,
    AnnotationCache,
    Annotator,
    ExampleRetriever,
    build_messages,
)
from polarshift.codebook import LABEL_KEYS, STANCES
from polarshift.retrieval import HashingEmbedder, VectorIndex
from polarshift.schema import extract_json, parse_annotation


def _valid(stance="disagree", **overrides) -> str:
    labels = dict.fromkeys(LABEL_KEYS, 0) | overrides
    return json.dumps({"is_political": True, "labels": labels, "stance": stance, "rationale": "r"})


class FakeBackend:
    model = "fake-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def complete(self, messages):
        self.calls.append(messages)
        return self.responses.pop(0)


def _gold_pool() -> pd.DataFrame:
    rows = []
    for i, text in enumerate(
        ["taxes on the middle class are too high", "you people are vermin", "great game last night"]
    ):
        rows.append(
            {
                "id": f"g{i}",
                "text": text,
                "parent_text": "p",
                "is_political": True,
                **dict.fromkeys(LABEL_KEYS, 0),
                "stance": "neither",
            }
        )
    rows[1]["contempt"] = 1
    return pd.DataFrame(rows)


def test_prompt_contains_every_label_and_stance():
    for k in (*LABEL_KEYS, *STANCES):
        assert k in SYSTEM_PROMPT
    assert "(unavailable)" in build_messages("hi there", None)[-1]["content"]


def test_extract_json_handles_fences_and_braces_in_strings():
    raw = 'Sure!\n```json\n{"a": "has } brace", "b": {"c": 1}}\n```'
    assert extract_json(raw) == {"a": "has } brace", "b": {"c": 1}}


@pytest.mark.parametrize(
    "bad",
    [
        '{"labels": {"gives_reason": 1}}',  # missing labels
        _valid().replace('"gives_reason": 0', '"gives_reason": 2'),  # out of range
        _valid().replace('"gives_reason": 0', '"gives_reason": 0, "made_up": 1'),  # unknown label
        _valid(stance="maybe"),  # unknown stance
    ],
)
def test_parse_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_annotation(bad)


def test_stance_is_normalised():
    assert parse_annotation(_valid(stance=" Agree ")).stance == "agree"


def test_retry_on_malformed_then_success(tmp_path):
    be = FakeBackend(["not json at all", _valid(contempt=1)])
    out = Annotator(be, AnnotationCache(tmp_path / "c.sqlite")).annotate_one("they are vermin")
    assert out["ok"] and out["contempt"] == 1 and out["stance"] == "disagree"
    assert len(be.calls) == 2


def test_failure_is_recorded_not_dropped():
    out = Annotator(FakeBackend(["nope"] * 3), max_parse_retries=2).annotate_one("x")
    assert out["ok"] is False and "error" in out


def test_cache_prevents_repeat_calls(tmp_path):
    cache = AnnotationCache(tmp_path / "c.sqlite")
    be = FakeBackend([_valid(gives_reason=1)])
    Annotator(be, cache).annotate_one("cites a study", "parent")
    out = Annotator(be, cache).annotate_one("cites a study", "parent")
    assert len(be.calls) == 1 and out["gives_reason"] == 1


def test_rag_inserts_most_similar_example_last():
    emb = HashingEmbedder()
    retriever = ExampleRetriever(VectorIndex.build(_gold_pool(), emb), emb, k=2)
    be = FakeBackend([_valid()])
    out = Annotator(be, retriever=retriever).annotate_one("those people are vermin", reply_id="r1")
    msgs = be.calls[0]
    # system + 2 examples (user/assistant pairs) + the real reply
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "vermin" in msgs[3]["content"]  # closest example sits right before the question
    assert json.loads(msgs[4]["content"])["labels"]["contempt"] == 1
    assert out["example_ids"].endswith("g1")


def test_rag_never_retrieves_the_reply_itself():
    emb = HashingEmbedder()
    retriever = ExampleRetriever(VectorIndex.build(_gold_pool(), emb), emb, k=3)
    ex = retriever.examples_for("you people are vermin", reply_id="g1")
    assert "g1" not in set(ex["id"])


def test_rag_and_zero_shot_are_cached_separately(tmp_path):
    cache = AnnotationCache(tmp_path / "c.sqlite")
    emb = HashingEmbedder()
    retriever = ExampleRetriever(VectorIndex.build(_gold_pool(), emb), emb, k=1)
    be = FakeBackend([_valid(), _valid()])
    Annotator(be, cache).annotate_one("same text")
    Annotator(be, cache, retriever).annotate_one("same text")
    assert len(be.calls) == 2


def test_annotate_frame_joins_columns_and_mode():
    df = pd.DataFrame({"id": ["1", "2"], "text": ["a b c", "d e f"], "parent_text": [None, "p"]})
    out = Annotator(FakeBackend([_valid(), _valid(stance="agree")])).annotate_frame(df)
    assert list(out["stance"]) == ["disagree", "agree"]
    assert set(LABEL_KEYS) <= set(out.columns) and (out["mode"] == "zero-shot").all()
