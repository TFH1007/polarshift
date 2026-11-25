import json
from pathlib import Path

import pandas as pd

from polarshift.cli import load_config, main

ROOT = Path(__file__).parents[1]
CFG = str(ROOT / "configs" / "default.yaml")
FIXTURE = str(ROOT / "tests" / "fixtures" / "pushshift_sample.jsonl")


def test_config_env_substitution_and_windows(monkeypatch):
    monkeypatch.setenv("POLARSHIFT_LLM_MODEL", "qwen2.5:7b")
    cfg = load_config(CFG)
    assert cfg["annotate"]["backend"]["model"] == "qwen2.5:7b"
    assert len(cfg["windows"]) == 8
    assert {w["season"] for w in cfg["windows"]} == {"spring", "election"}


def test_synth_score_analyze_end_to_end(tmp_path):
    scored = tmp_path / "scored.parquet"
    main(
        [
            "--config",
            CFG,
            "synth",
            "--out",
            str(scored),
            "--per-cell",
            "200",
            "--election-bump",
            "0.1",
        ]
    )
    main(
        [
            "--config",
            CFG,
            "analyze",
            str(scored),
            "--out-dir",
            str(tmp_path / "res"),
            "--source",
            "synthetic",
        ]
    )
    res = json.loads((tmp_path / "res" / "results.json").read_text())
    assert res["cells"] == 24 and res["source"] == "synthetic"
    assert res["clear_election_differences"] > 0
    for name in (
        "overview",
        "disagreement",
        "agreement_styles",
        "election_vs_spring",
        "change_since_2012",
    ):
        assert len(pd.read_csv(tmp_path / "res" / f"{name}.csv")) > 0


def test_ingest_then_sample_excluding_gold(tmp_path):
    replies = tmp_path / "replies.parquet"
    main(["--config", CFG, "ingest", FIXTURE, "--out", str(replies)])
    df = pd.read_parquet(replies)
    assert set(df["id"]) == {"a1", "a2", "b1"}
    gold = tmp_path / "gold.parquet"
    df.head(1).to_parquet(gold)
    main(
        [
            "--config",
            CFG,
            "sample",
            str(replies),
            "--out",
            str(tmp_path / "s.parquet"),
            "--exclude",
            str(gold),
        ]
    )
    assert len(pd.read_parquet(tmp_path / "s.parquet")) == 2


def test_embed_builds_index(tmp_path):
    scored = tmp_path / "scored.parquet"
    main(["--config", CFG, "synth", "--out", str(scored), "--per-cell", "5"])
    main(
        ["--config", CFG, "embed", str(scored), "--out", str(tmp_path / "ix"), "--kind", "hashing"]
    )
    assert (tmp_path / "ix" / "vectors.npy").exists()
