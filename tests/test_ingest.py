from datetime import datetime, timezone
from pathlib import Path

from polarshift.ingest import (
    Window,
    clean_text,
    ingest_file,
    normalize_record,
    reservoir_by_window,
    windows_from_config,
)

FIXTURE = Path(__file__).parent / "fixtures" / "pushshift_sample.jsonl"
WINDOWS = windows_from_config(
    [
        {"year": 2012, "season": "spring", "start": "2012-03-01", "end": "2012-06-01"},
        {"year": 2012, "season": "election", "start": "2012-09-01", "end": "2012-12-01"},
    ]
)


def test_ingest_keeps_only_valid_replies_in_windows():
    df = ingest_file(FIXTURE, WINDOWS, per_cell=100).set_index("id")
    # dropped: p1/a6 top-level, a3 deleted, a4 bot, a5 too short, a7 outside every window,
    # b2 parent missing
    assert set(df.index) == {"a1", "a2", "b1"}
    assert df.loc["a2", "parent_id"] == "a1"
    assert df.loc["a2", "parent_text"].startswith("I see your point")
    assert df.loc["a1", "window"] == "2012-election" and df.loc["b1", "season"] == "spring"
    assert set(df["community"]) == {"conservative"}  # lower-cased
    assert str(df["timestamp"].dt.tz) == "UTC"


def test_clean_text_strips_quotes_and_urls():
    out = clean_text("> they said this\nreal reply https://x.com/y  here")
    assert out == "real reply <URL> here"


def test_top_level_comments_are_dropped():
    rec = {
        "id": "x",
        "body": "a comment on the post",
        "created_utc": 1,
        "parent_id": "t3_abc",
        "author": "u",
        "subreddit": "liberal",
    }
    assert normalize_record(rec) is None


def test_window_bounds_are_start_inclusive_end_exclusive():
    w = Window(
        "t",
        2012,
        "spring",
        datetime(2012, 3, 1, tzinfo=timezone.utc),
        datetime(2012, 6, 1, tzinfo=timezone.utc),
    )
    assert w.contains(datetime(2012, 3, 1, tzinfo=timezone.utc))
    assert not w.contains(datetime(2012, 6, 1, tzinfo=timezone.utc))


def test_reservoir_respects_cap_and_is_deterministic():
    recs = [
        {
            "id": str(i),
            "body": f"reply number {i} about the senate vote",
            "created_utc": 1333000000 + i * 60,
            "subreddit": "liberal",
            "parent_id": "t1_p",
            "author": "u",
            "score": 1,
        }
        for i in range(1000)
    ]
    s1 = reservoir_by_window(recs, WINDOWS, per_cell=50, seed=1)
    s2 = reservoir_by_window(recs, WINDOWS, per_cell=50, seed=1)
    assert len(s1) == 50
    assert [r["id"] for r in s1] == [r["id"] for r in s2]
    assert max(int(r["id"]) for r in s1) > 500  # uniform, not just the first 50
