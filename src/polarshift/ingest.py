"""Read Reddit comment files and build a random sample of replies per subreddit and week.

Input: Arctic Shift / Pushshift-format comment files (.jsonl, or .zst compressed),
one JSON comment per line. Files can be large, so we read them line by line, twice:

1. Pass 1 keeps a random sample of replies for each (community, window),
   e.g. (conservative, 2016-election).
2. Pass 2 finds the parent comment of each sampled reply, so the AI can see
   what the reply was answering.
"""

from __future__ import annotations

import io
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from polarshift.schema import REPLY_COLUMNS

REMOVED = {"[deleted]", "[removed]", ""}
BOT_AUTHORS = {"AutoModerator", "[deleted]"}
_URL = re.compile(r"https?://\S+")
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class Window:
    """A time window to sample from, e.g. the 2016 election week."""

    name: str  # "2016-election"
    year: int  # 2016
    season: str  # "election" | "spring"
    start: datetime  # inclusive
    end: datetime  # exclusive

    def contains(self, ts: datetime) -> bool:
        return self.start <= ts < self.end


def windows_from_config(items: list[dict]) -> list[Window]:
    """Build Window objects from the ``windows`` list in configs/default.yaml."""
    out = []
    for w in items:
        start = datetime.fromisoformat(str(w["start"])).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(str(w["end"])).replace(tzinfo=timezone.utc)
        out.append(Window(f"{w['year']}-{w['season']}", int(w["year"]), w["season"], start, end))
    return out


# --------------------------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------------------------
def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield JSON records from ``.jsonl`` or zstd-compressed ``.zst`` files."""
    path = Path(path)
    if path.suffix == ".zst":
        try:
            import zstandard
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            raise ImportError("pip install 'polarshift[ingest]' to read .zst dumps") from e
        with path.open("rb") as fh:
            dctx = zstandard.ZstdDecompressor(max_window_size=2**31)
            with dctx.stream_reader(fh) as reader:
                text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                for line in text:
                    if line.strip():
                        yield json.loads(line)
    else:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def normalize_record(rec: dict) -> dict | None:
    """Map a Pushshift record onto our reply schema.

    Returns ``None`` for anything we do not keep: deleted text, bots, and TOP-LEVEL comments
    (Only study replies, because reasoning and stance are aimed at another person).
    """
    text = rec.get("body") or ""
    author = rec.get("author")
    ts = rec.get("created_utc")
    parent = rec.get("parent_id") or ""
    if text.strip() in REMOVED or author in BOT_AUTHORS or ts is None or rec.get("id") is None:
        return None
    if not parent.startswith("t1_"):  # t3_ = replying to the post itself -> top-level
        return None
    return {
        "id": str(rec["id"]),
        "text": text,
        "timestamp": datetime.fromtimestamp(int(float(ts)), tz=timezone.utc),
        "community": (rec.get("subreddit") or "").lower(),
        "parent_id": parent[3:],
        "parent_text": None,
        "author": author,
        "score": rec.get("score"),
    }


def clean_text(text: str, max_chars: int = 2000) -> str:
    """Light cleanup: drop quoted lines, replace URLs, collapse whitespace."""
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith(">")]
    text = _URL.sub("<URL>", " ".join(lines))
    text = _WS.sub(" ", text).strip()
    return text[:max_chars]


# --------------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------------
def reservoir_by_window(
    records: Iterable[dict],
    windows: list[Window],
    per_cell: int,
    min_words: int = 5,
    seed: int = 13,
) -> list[dict]:
    """Uniform random sample of ``per_cell`` replies per (community, window), in one pass.

    Reservoir sampling (Algorithm R): keep the first ``per_cell`` items; after that, the n-th
    item replaces a random kept item with probability per_cell / n. Every reply in the cell
    ends up equally likely to be kept, without knowing the cell's size in advance.
    """
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    seen: dict[tuple[str, str], int] = defaultdict(int)
    for raw in records:
        rec = normalize_record(raw)
        if rec is None:
            continue
        window = next((w for w in windows if w.contains(rec["timestamp"])), None)
        if window is None:
            continue
        rec["text"] = clean_text(rec["text"])
        if len(rec["text"].split()) < min_words:
            continue
        rec.update(window=window.name, year=window.year, season=window.season)
        key = (rec["community"], window.name)
        seen[key] += 1
        cell = cells[key]
        if len(cell) < per_cell:
            cell.append(rec)
        else:
            j = rng.randrange(seen[key])
            if j < per_cell:
                cell[j] = rec
    return [r for k in sorted(cells) for r in cells[k]]


def attach_parents(sample: list[dict], records: Iterable[dict]) -> list[dict]:
    """Second streaming pass: fill in ``parent_text`` for every sampled reply."""
    wanted = {r["parent_id"] for r in sample}
    found: dict[str, str] = {}
    for raw in records:
        cid = raw.get("id")
        if cid in wanted:
            body = raw.get("body", "")
            if body not in REMOVED:
                found[cid] = clean_text(body, max_chars=800)
            if len(found) == len(wanted):
                break
    for r in sample:
        r["parent_text"] = found.get(r["parent_id"])
    return sample


def ingest_file(
    path: str | Path,
    windows: list[Window],
    per_cell: int = 600,
    min_words: int = 4,
    seed: int = 13,
    require_parent: bool = True,
) -> pd.DataFrame:
    """Full two-pass ingest of one dump file into a reply table."""
    sample = reservoir_by_window(iter_jsonl(path), windows, per_cell, min_words, seed)
    sample = attach_parents(sample, iter_jsonl(path))
    df = pd.DataFrame(sample, columns=REPLY_COLUMNS)
    if require_parent:  # a reply whose parent was deleted cannot be judged for stance
        df = df[df["parent_text"].notna()].reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df
