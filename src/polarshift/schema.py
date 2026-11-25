"""Typed records that flow through the pipeline, and parsing of LLM output."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from polarshift.codebook import LABEL_KEYS

# Canonical column order for reply tables (parquet on disk).
REPLY_COLUMNS = [
    "id",
    "text",
    "timestamp",
    "community",
    "window",
    "year",
    "season",
    "parent_id",
    "parent_text",
    "author",
    "score",
]


class Annotation(BaseModel):
    """One LLM (or human) judgement of a single reply."""

    is_political: bool = True
    labels: dict[str, int] = Field(default_factory=dict)
    stance: Literal["agree", "disagree", "neither"] = "neither"
    rationale: str = ""

    @field_validator("labels")
    @classmethod
    def _check_labels(cls, v: dict[str, int]) -> dict[str, int]:
        unknown = set(v) - set(LABEL_KEYS)
        if unknown:
            raise ValueError(f"unknown labels: {sorted(unknown)}")
        missing = set(LABEL_KEYS) - set(v)
        if missing:
            raise ValueError(f"missing labels: {sorted(missing)}")
        out: dict[str, int] = {}
        for k, val in v.items():
            if isinstance(val, bool):
                val = int(val)
            if val not in (0, 1):
                raise ValueError(f"label {k} must be 0/1, got {val!r}")
            out[k] = int(val)
        return out

    @field_validator("stance", mode="before")
    @classmethod
    def _normalize_stance(cls, v: str) -> str:
        return v.strip().lower() if isinstance(v, str) else v

    def flat(self) -> dict[str, int | bool | str]:
        """One flat dict, ready to become a table row."""
        return {
            "is_political": self.is_political,
            **self.labels,
            "stance": self.stance,
            "rationale": self.rationale,
        }


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(raw: str) -> dict:
    """Pull the first JSON object out of a model response (tolerates code fences and chatter)."""
    m = _FENCE.search(raw)
    candidate = m.group(1) if m else raw
    start = candidate.find("{")
    if start == -1:
        raise ValueError("no JSON object in response")
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(candidate[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(candidate[start : i + 1])
    raise ValueError("unterminated JSON object in response")


def parse_annotation(raw: str) -> Annotation:
    return Annotation.model_validate(extract_json(raw))
