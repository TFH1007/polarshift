"""Send replies to an LLM and get labels back, with optional RAG examples.

- Works with any OpenAI-compatible chat endpoint. I used Ollama running qwen2.5:7b locally.
- Two modes, compared on the same 75 test replies:
    - zero-shot: the LLM sees only the codebook and the reply.
    - RAG: the LLM also sees the 4 most similar hand-labeled replies from the
      pool, with my labels, as worked examples.
- Temperature 0, and every answer is cached in SQLite, so re-running gives the
  same result without calling the model again.
- Answers are checked against the Annotation schema. Broken answers are retried
  with the error shown to the model, and recorded as failures if they still fail.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import pandas as pd
from pydantic import ValidationError

from polarshift.codebook import CODEBOOK_VERSION, LABEL_KEYS, render_codebook
from polarshift.retrieval import Embedder, VectorIndex
from polarshift.schema import Annotation, parse_annotation

log = logging.getLogger(__name__)

PROMPT_VERSION = "3.1.0"

_JSON_SHAPE = (
    '{"is_political": true, "labels": {'
    + ", ".join(f'"{k}": 0' for k in LABEL_KEYS)
    + '}, "stance": "agree|disagree|neither", "rationale": "<one short sentence>"}'
)

SYSTEM_PROMPT = f"""You are an expert annotator of political discourse, trained in \
deliberation research. You label ONE Reddit reply at a time using the codebook below.

The labels are independent: a reply may have several or none. The stance describes \
how the reply relates to its PARENT comment. Judge the reply's rhetorical FUNCTION, not \
whether you agree with it, and apply every label the same way whichever party or ideology \
the reply favours. Label only the reply; use the parent only as context.

Sarcasm and irony: label what the reply MEANS, not its literal words. For example, \
'Oh sure, because tax cuts always pay for themselves' disagrees with tax cuts.

Swearing alone is not an insult; it must be aimed at a person, group, idea, or policy. \
Neutral jokes get no label.

{render_codebook()}

Also set "is_political" to false if the reply is not about politics, policy, or political \
groups (e.g. pure off-topic chatter).

Respond with ONLY a JSON object of this exact shape:
{_JSON_SHAPE}"""


def format_reply(text: str, parent_text: str | None) -> str:
    parent = parent_text if isinstance(parent_text, str) and parent_text else "(unavailable)"
    return f"PARENT COMMENT:\n{parent}\n\nREPLY TO LABEL:\n{text}"


def gold_answer_json(row: pd.Series) -> str:
    """Render a hand-labeled gold row as the JSON answer the LLM should have given."""
    ann = Annotation(
        is_political=bool(row["is_political"]),
        labels={k: int(row[k]) for k in LABEL_KEYS},
        stance=str(row["stance"]),
        rationale="(human label)",
    )
    return json.dumps(
        {
            "is_political": ann.is_political,
            "labels": ann.labels,
            "stance": ann.stance,
            "rationale": ann.rationale,
        }
    )


def build_messages(
    text: str, parent_text: str | None = None, examples: pd.DataFrame | None = None
) -> list[dict[str, str]]:
    """System prompt, then (optionally) worked examples as past turns, then the reply."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if examples is not None:
        for _, ex in examples.iterrows():
            messages.append(
                {"role": "user", "content": format_reply(ex["text"], ex["parent_text"])}
            )
            messages.append({"role": "assistant", "content": gold_answer_json(ex)})
    messages.append({"role": "user", "content": format_reply(text, parent_text)})
    return messages


# --------------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------------
class ChatBackend(Protocol):
    model: str

    def complete(self, messages: list[dict[str, str]]) -> str: ...


class OpenAICompatibleBackend:
    """Minimal client for any OpenAI-compatible chat endpoint (Ollama: http://localhost:11434/v1)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 5,
        json_mode: bool = True,
        temperature: float = 0.0,
    ) -> None:
        import httpx

        self.model = model
        self.max_retries = max_retries
        self.json_mode = json_mode
        self.temperature = temperature
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    def complete(self, messages: list[dict[str, str]]) -> str:
        import httpx

        payload: dict = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        for attempt in range(self.max_retries):
            try:
                r = self._client.post("/chat/completions", json=payload)
                if r.status_code == 429 or r.status_code >= 500:
                    raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                if attempt == self.max_retries - 1:
                    raise
                wait = min(2**attempt, 30)
                log.warning("backend error (%s); retrying in %ss", e, wait)
                time.sleep(wait)
        raise RuntimeError("unreachable")


# --------------------------------------------------------------------------------------------
# Retrieval of worked examples (RAG)
# --------------------------------------------------------------------------------------------
class ExampleRetriever:
    """Finds the k hand-labeled pool replies most similar to the reply being labeled."""

    def __init__(self, pool_index: VectorIndex, embedder: Embedder, k: int = 4) -> None:
        self.index = pool_index
        self.embedder = embedder
        self.k = k

    def examples_for(self, text: str, reply_id: str | None = None) -> pd.DataFrame:
        query = self.embedder.encode([text])[0]
        exclude = {reply_id} if reply_id else None
        hits = self.index.search(query, k=self.k, exclude_ids=exclude)
        return hits.iloc[::-1]  # most similar example last, i.e. closest to the real question


# --------------------------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------------------------
class AnnotationCache:
    """Thread-safe SQLite cache of parsed model outputs."""

    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS ann (key TEXT PRIMARY KEY, model TEXT, payload TEXT)"
            )
            self._conn.commit()

    @staticmethod
    def key(model: str, text: str, parent_text: str | None, mode: str = "zero-shot") -> str:
        h = hashlib.sha256()
        for part in (model, PROMPT_VERSION, CODEBOOK_VERSION, mode, text, parent_text or ""):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT payload FROM ann WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, model: str, payload: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO ann VALUES (?, ?, ?)", (key, model, json.dumps(payload))
            )
            self._conn.commit()


# --------------------------------------------------------------------------------------------
# Annotator
# --------------------------------------------------------------------------------------------
class Annotator:
    def __init__(
        self,
        backend: ChatBackend,
        cache: AnnotationCache | None = None,
        retriever: ExampleRetriever | None = None,
        max_parse_retries: int = 2,
    ) -> None:
        self.backend = backend
        self.cache = cache
        self.retriever = retriever
        self.max_parse_retries = max_parse_retries

    @property
    def mode(self) -> str:
        return f"rag-k{self.retriever.k}" if self.retriever else "zero-shot"

    def annotate_one(
        self, text: str, parent_text: str | None = None, reply_id: str | None = None
    ) -> dict:
        examples = self.retriever.examples_for(text, reply_id) if self.retriever else None
        mode = self.mode
        if examples is not None:
            mode += ":" + ",".join(examples["id"].astype(str))
        key = AnnotationCache.key(self.backend.model, text, parent_text, mode)
        if self.cache and (hit := self.cache.get(key)) is not None:
            return hit

        messages = build_messages(text, parent_text, examples)
        result: dict
        for attempt in range(self.max_parse_retries + 1):
            raw = self.backend.complete(messages)
            try:
                result = {"ok": True, **parse_annotation(raw).flat()}
                break
            except (ValueError, ValidationError) as e:
                if attempt == self.max_parse_retries:
                    result = {"ok": False, "error": str(e)[:300]}
                    break
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"Invalid output ({e}). Return ONLY valid JSON."},
                ]
        if examples is not None:
            result["example_ids"] = ",".join(examples["id"].astype(str))
        if self.cache:
            self.cache.put(key, self.backend.model, result)
        return result

    def annotate_frame(
        self,
        df: pd.DataFrame,
        workers: int = 1,
        progress: Callable[[int], None] | None = None,
    ) -> pd.DataFrame:
        """Annotate every row of ``df``; returns ``df`` joined with label columns.

        Keep ``workers=1`` for a local Ollama model (it processes one request at a time);
        raise it for a hosted API.
        """
        parents = df["parent_text"] if "parent_text" in df else pd.Series([None] * len(df))
        jobs = list(zip(df["text"], parents, df["id"].astype(str), strict=True))

        def run(job: tuple[str, str | None, str]) -> dict:
            text, parent, rid = job
            out = self.annotate_one(text, parent if isinstance(parent, str) else None, rid)
            if progress:
                progress(1)
            return out

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run, jobs))
        ann = pd.DataFrame(results, index=df.index)
        ann["annotator"] = self.backend.model
        ann["mode"] = self.mode
        n_fail = int((~ann["ok"].astype(bool)).sum())
        if n_fail:
            log.warning("%d/%d annotations failed validation", n_fail, len(ann))
        return df.drop(columns=[c for c in ann.columns if c in df.columns]).join(ann)
