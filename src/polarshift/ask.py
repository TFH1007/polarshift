"""Ask PolarShift: question answering over the labeled replies, with citations (RAG).

1. Retrieve: embed the question, find the most similar replies (optionally only from one
   year, season or subreddit).
2. Augment: put those replies, numbered and with their labels, into the prompt.
3. Generate: the LLM answers using ONLY those replies and cites them as [1], [2], ...

Grounding the answer in retrieved replies, and returning them alongside it, lets a reader
check every claim against the real text instead of trusting the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from polarshift.annotate import ChatBackend
from polarshift.retrieval import Embedder, VectorIndex
from polarshift.scoring import FLAGS

ASK_SYSTEM_PROMPT = """You answer questions about how people argued in political Reddit \
threads, using ONLY the numbered replies provided. Each reply shows its subreddit, time \
window and labels (reasoning, insult, team signaling, goodwill, stance toward its parent).

Rules:
- Cite the replies you rely on as [1], [2], ... right after the claim they support.
- If the replies do not answer the question, say so plainly. Do not use outside knowledge.
- These replies are a small sample. Describe what they show; never claim it holds for \
all of Reddit.
- Be concise: at most two short paragraphs."""

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class Answer:
    question: str
    text: str
    sources: pd.DataFrame  # the retrieved replies, numbered from 1 in column "n"
    cited: list[int]  # which source numbers the answer actually cites


def _describe(row: pd.Series) -> str:
    flags = [name for name in FLAGS if row.get(name)]
    tags = ", ".join(flags) if flags else "no labels"
    stance = row.get("stance", "?")
    return f"r/{row['community']} | {row['window']} | {tags} | stance: {stance}"


def build_ask_messages(question: str, sources: pd.DataFrame) -> list[dict[str, str]]:
    blocks = [f"[{int(r['n'])}] ({_describe(r)})\n{r['text']}" for _, r in sources.iterrows()]
    user = "REPLIES:\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"
    return [{"role": "system", "content": ASK_SYSTEM_PROMPT}, {"role": "user", "content": user}]


class Asker:
    def __init__(self, index: VectorIndex, embedder: Embedder, backend: ChatBackend) -> None:
        self.index = index
        self.embedder = embedder
        self.backend = backend

    def retrieve(
        self,
        question: str,
        k: int = 8,
        year: int | None = None,
        season: str | None = None,
        community: str | None = None,
    ) -> pd.DataFrame:
        rows = self.index.rows
        mask = np.ones(len(rows), dtype=bool)
        if year is not None:
            mask &= (rows["year"] == year).to_numpy()
        if season is not None:
            mask &= (rows["season"] == season).to_numpy()
        if community is not None:
            mask &= (rows["community"] == community.lower().removeprefix("r/")).to_numpy()
        hits = self.index.search(self.embedder.encode([question])[0], k=k, mask=mask)
        return hits.assign(n=range(1, len(hits) + 1))

    def ask(self, question: str, k: int = 8, **filters) -> Answer:
        sources = self.retrieve(question, k=k, **filters)
        if sources.empty:
            return Answer(question, "No replies match those filters.", sources, [])
        text = self.backend.complete(build_ask_messages(question, sources))
        nums = (int(n) for group in _CITATION.findall(text) for n in group.split(","))
        cited = sorted({n for n in nums if 1 <= n <= len(sources)})
        return Answer(question, text.strip(), sources, cited)
