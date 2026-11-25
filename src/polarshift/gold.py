"""The human labeled set:

It has two jobs:
1. Ground truth for measuring how well the LLM (and later the small model) labels replies.
2. A pool of worked examples for retrieval-augmented labeling (RAG).

Those two jobs must never share a reply. If a test reply were also in the retrieval pool,
the LLM would be shown the answer. So the gold set is split once, at random, into
``pool`` and ``test`` halves, and only the pool is ever retrieved from.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from polarshift.codebook import LABEL_KEYS
from polarshift.schema import Annotation

GOLD_LABEL_COLUMNS = ["is_political", *LABEL_KEYS, "stance"]


def sample_for_labeling(replies: pd.DataFrame, n: int = 300, seed: int = 101) -> pd.DataFrame:
    """Pick ``n`` replies spread evenly across every (community, window) cell."""
    n_cells = replies.groupby(["community", "window"]).ngroups
    per_cell = max(1, -(-n // n_cells))  # ceiling division
    shuffled = replies.sample(frac=1.0, random_state=seed)
    picked = shuffled.groupby(["community", "window"]).head(per_cell)
    return picked.head(n).reset_index(drop=True)


def export_csv(sample: pd.DataFrame, path: str | Path) -> None:
    """Write a CSV to label in a spreadsheet. Window and community are hidden on purpose:
    seeing the year or subreddit could bias your judgement."""
    out = sample[["id", "parent_text", "text"]].copy()
    for col in GOLD_LABEL_COLUMNS:
        out[col] = ""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def _is_yes(value, default):
    """Read a spreadsheet cell as yes/no.

    Accepts 1, 0, 1.0, 0.0, true, false (spreadsheets often save numbers as 1.0).
    An empty cell gives `default`. Anything else is a typo, so it raises an error.
    """
    text = str(value).strip().lower()
    if text == "":
        return default
    if text in ("1", "1.0", "true", "yes"):
        return True
    if text in ("0", "0.0", "false", "no"):
        return False
    raise ValueError(f"expected 0 or 1, got {value!r}")


def import_csv(path: str | Path, replies: pd.DataFrame) -> pd.DataFrame:
    """Read your labeled CSV, validate every row, and join back the reply metadata.

    Raises ``ValueError`` naming the first bad row, so typos are caught immediately.
    """
    raw = pd.read_csv(path, dtype=str).fillna("")
    rows = []
    for i, r in raw.iterrows():
        try:
            ann = Annotation(
                is_political=_is_yes(r["is_political"], default=True),
                labels={k: int(_is_yes(r[k], default=False)) for k in LABEL_KEYS},
                stance=r["stance"] or "neither",
            )
        except Exception as e:
            raise ValueError(f"row {i + 2} (id={r['id']}): {e}") from e
        rows.append({"id": r["id"], **ann.flat()})
    labels = pd.DataFrame(rows).drop(columns="rationale")
    meta = replies.drop(columns=[c for c in labels.columns if c != "id" and c in replies])
    return meta.merge(labels, on="id", how="inner")


def split_pool_test(gold: pd.DataFrame, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random 50/50 split into a retrieval pool and a held-out test set."""
    shuffled = gold.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    half = len(shuffled) // 2
    return shuffled.iloc[:half].reset_index(drop=True), shuffled.iloc[half:].reset_index(drop=True)
