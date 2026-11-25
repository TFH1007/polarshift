"""Command-line entry point: ``polarshift <command> ...``.

The pipeline, in order (each command reads the previous one's output):

    ingest         comment files            -> data/replies.parquet
    gold-export    replies               -> data/gold/to_label.csv
    gold-import    your labeled csv      -> data/gold/{gold,pool,test}.parquet
    embed          a reply table         -> a vector index directory
    sample         replies               -> data/to_annotate.parquet   (2,400 for the LLM)
    annotate       replies (+ RAG pool)  -> labeled replies
    agree          gold vs labeled runs  -> results/eval_*.csv
    score          labeled replies       -> replies with flags
    analyze        scored replies        -> results/*.csv + results/results.json
    ask            a question            -> an answer citing real replies

``synth`` makes a synthetic dataset with planted effects for testing the analysis.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path

import pandas as pd
import yaml

log = logging.getLogger("polarshift")
_ENV = re.compile(r"\$\{(\w+)\}")


def load_config(path: str | Path) -> dict:
    """Read the YAML config, filling ${VAR} placeholders from environment variables."""
    text = Path(path).read_text()
    text = _ENV.sub(lambda m: os.environ.get(m.group(1), ""), text)
    return yaml.safe_load(text)


def _read(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def _write(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("wrote %s rows -> %s", len(df), path)


def _backend(cfg: dict, json_mode: bool | None = None):
    from polarshift.annotate import OpenAICompatibleBackend

    b = cfg["annotate"]["backend"]
    if not b["base_url"] or not b["model"]:
        raise SystemExit(
            "Set POLARSHIFT_LLM_URL and POLARSHIFT_LLM_MODEL first, e.g.\n"
            "  export POLARSHIFT_LLM_URL=http://localhost:11434/v1\n"
            "  export POLARSHIFT_LLM_MODEL=qwen2.5:7b"
        )
    return OpenAICompatibleBackend(
        b["base_url"],
        b["model"],
        api_key=os.environ.get(b.get("api_key_env", ""), None),
        json_mode=b.get("json_mode", True) if json_mode is None else json_mode,
    )


def _embedder(cfg: dict, kind: str | None = None):
    from polarshift.retrieval import make_embedder

    e = cfg["embed"]
    return make_embedder(kind or e["kind"], e["model"])


# --------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------
def cmd_ingest(a: argparse.Namespace, cfg: dict) -> None:
    from polarshift.ingest import ingest_file, windows_from_config

    windows = windows_from_config(cfg["windows"])
    ic = cfg["ingest"]
    frames = [
        ingest_file(p, windows, per_cell=ic["per_cell"], min_words=ic["min_words"])
        for p in a.inputs
    ]
    df = pd.concat(frames, ignore_index=True)
    _write(df, a.out)
    print(df.groupby(["community", "window"]).size().unstack(fill_value=0).to_string())


def cmd_sample(a: argparse.Namespace, cfg: dict) -> None:
    """Pick ``annotate.per_cell`` replies per cell for the LLM, skipping gold replies."""
    df = _read(a.input)
    if a.exclude:
        df = df[~df["id"].isin(_read(a.exclude)["id"])]
    n = cfg["annotate"]["per_cell"]
    out = (
        df.sample(frac=1.0, random_state=a.seed)
        .groupby(["community", "window"], sort=True)
        .head(n)
        .sort_values(["community", "window"])
    )
    _write(out.reset_index(drop=True), a.out)


def cmd_gold_export(a: argparse.Namespace, cfg: dict) -> None:
    from polarshift.gold import export_csv, sample_for_labeling

    sample = sample_for_labeling(_read(a.input), n=cfg["gold"]["n"])
    export_csv(sample, a.out)
    print(f"Wrote {len(sample)} replies to {a.out}. Label them, then run gold-import.")


def cmd_gold_import(a: argparse.Namespace, cfg: dict) -> None:
    from polarshift.gold import import_csv, split_pool_test

    gold = import_csv(a.csv, _read(a.replies))
    pool, test = split_pool_test(gold)
    out = Path(a.out_dir)
    _write(gold, out / "gold.parquet")
    _write(pool, out / "pool.parquet")
    _write(test, out / "test.parquet")
    print(f"gold: {len(gold)}  pool (for retrieval): {len(pool)}  test (for scoring): {len(test)}")


def cmd_embed(a: argparse.Namespace, cfg: dict) -> None:
    from polarshift.retrieval import VectorIndex

    df = _read(a.input)
    index = VectorIndex.build(df, _embedder(cfg, a.kind))
    index.save(a.out)
    print(f"indexed {len(df)} rows with {index.embedder_name} -> {a.out}")


def cmd_annotate(a: argparse.Namespace, cfg: dict) -> None:
    from tqdm import tqdm

    from polarshift.annotate import AnnotationCache, Annotator, ExampleRetriever
    from polarshift.retrieval import VectorIndex

    backend = _backend(cfg)
    retriever = None
    if a.rag_pool:
        pool = VectorIndex.load(a.rag_pool)
        k = a.k or cfg["annotate"]["rag_k"]
        retriever = ExampleRetriever(pool, _embedder(cfg, a.kind), k=k)
    df = _read(a.input)
    if a.limit:
        df = df.head(a.limit)
    ann = Annotator(backend, AnnotationCache(a.cache), retriever)
    with tqdm(total=len(df), desc=f"annotate[{backend.model}, {ann.mode}]") as bar:
        out = ann.annotate_frame(df, workers=cfg["annotate"]["workers"], progress=bar.update)
    _write(out, a.out)


def cmd_agree(a: argparse.Namespace, cfg: dict) -> None:
    from polarshift.agreement import agreement_report, compare_runs

    gold = _read(a.reference)
    names = a.names or [Path(c).stem for c in a.candidates]
    reports = {}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, path in zip(names, a.candidates, strict=True):
        rep = agreement_report(gold, _read(path))
        rep.to_csv(out / f"eval_{name}.csv", index=False)
        reports[name] = rep
        print(f"\n== {name} ==\n{rep.round(3).to_string(index=False)}")
    summary = compare_runs(reports)
    summary.to_csv(out / "eval_summary.csv", index=False)
    print(f"\n== summary ==\n{summary.round(3).to_string(index=False)}")


def cmd_score(a: argparse.Namespace, cfg: dict) -> None:
    from polarshift.scoring import score_replies

    _write(score_replies(_read(a.input)), a.out)


def cmd_analyze(a: argparse.Namespace, cfg: dict) -> None:
    from polarshift.analysis import clear, run_all

    df = _read(a.input)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = run_all(df)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    # A small, browsable set of real replies per cell for the app.
    cols = [
        "community",
        "window",
        "year",
        "season",
        "text",
        "stance",
        "reasons",
        "insults",
        "team_signals",
        "goodwill",
        "agree_style",
    ]
    examples = df.groupby(["community", "window"]).head(8)[cols]
    examples.to_parquet(out / "examples.parquet", index=False)
    results = {
        "n_replies": len(df),
        "cells": int(df.groupby(["community", "window"]).ngroups),
        "clear_election_differences": int(tables["election_vs_spring"].apply(clear, axis=1).sum()),
        "clear_changes_since_2012": int(tables["change_since_2012"].apply(clear, axis=1).sum()),
        "source": a.source,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def cmd_ask(a: argparse.Namespace, cfg: dict) -> None:
    from polarshift.ask import Asker
    from polarshift.retrieval import VectorIndex

    asker = Asker(VectorIndex.load(a.index), _embedder(cfg, a.kind), _backend(cfg, json_mode=False))
    ans = asker.ask(a.question, k=a.k, year=a.year, season=a.season, community=a.community)
    print(ans.text, "\n")
    for _, r in ans.sources.iterrows():
        mark = "*" if int(r["n"]) in ans.cited else " "
        print(f"{mark}[{int(r['n'])}] r/{r['community']} {r['window']}: {r['text'][:140]}")


def cmd_synth(a: argparse.Namespace, cfg: dict) -> None:
    from polarshift.scoring import score_replies
    from polarshift.synthetic import make_replies

    df = make_replies(
        per_cell=a.per_cell,
        insult_change_per_cycle=a.insult_change,
        election_insult_bump=a.election_bump,
        seed=a.seed,
    )
    _write(score_replies(df), a.out)


# --------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="polarshift", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="stream dump files into a window-stratified reply sample")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--out", default="data/replies.parquet")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("sample", help="per-cell sample of replies for LLM labeling")
    s.add_argument("input")
    s.add_argument("--out", default="data/to_annotate.parquet")
    s.add_argument("--exclude", help="table whose ids to leave out (e.g. the gold set)")
    s.add_argument("--seed", type=int, default=13)
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("gold-export", help="CSV of replies for you to label by hand")
    s.add_argument("input")
    s.add_argument("--out", default="data/gold/to_label.csv")
    s.set_defaults(fn=cmd_gold_export)

    s = sub.add_parser("gold-import", help="validate your labeled CSV; split into pool/test")
    s.add_argument("csv")
    s.add_argument("--replies", default="data/replies.parquet")
    s.add_argument("--out-dir", default="data/gold")
    s.set_defaults(fn=cmd_gold_import)

    s = sub.add_parser("embed", help="build a vector index over a reply table")
    s.add_argument("input")
    s.add_argument("--out", required=True)
    s.add_argument("--kind", help="override embed.kind (sentence-transformers|hashing)")
    s.set_defaults(fn=cmd_embed)

    s = sub.add_parser("annotate", help="LLM labeling, zero-shot or with --rag-pool")
    s.add_argument("input")
    s.add_argument("--out", required=True)
    s.add_argument("--rag-pool", help="vector index dir of the gold POOL (enables RAG)")
    s.add_argument("--k", type=int, default=0, help="examples per reply (default: config)")
    s.add_argument("--kind", help="override embed.kind")
    s.add_argument("--cache", default="data/cache/annotations.sqlite")
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=cmd_annotate)

    s = sub.add_parser("agree", help="score one or more labeled runs against your gold labels")
    s.add_argument("reference")
    s.add_argument("candidates", nargs="+")
    s.add_argument("--names", nargs="*")
    s.add_argument("--out-dir", default="results")
    s.set_defaults(fn=cmd_agree)

    s = sub.add_parser("score", help="turn labels into per-reply flags")
    s.add_argument("input")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_score)

    s = sub.add_parser("analyze", help="all result tables + results.json")
    s.add_argument("input")
    s.add_argument("--out-dir", default="results")
    s.add_argument("--source", default="real", help="label written into results.json")
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("ask", help="Ask PolarShift: answer a question citing real replies")
    s.add_argument("question")
    s.add_argument("--index", default="data/index/scored")
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--year", type=int)
    s.add_argument("--season", choices=["spring", "election"])
    s.add_argument("--community")
    s.add_argument("--kind", help="override embed.kind")
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("synth", help="synthetic labeled replies with planted effects")
    s.add_argument("--out", required=True)
    s.add_argument("--per-cell", type=int, default=300)
    s.add_argument("--insult-change", type=float, default=0.03)
    s.add_argument("--election-bump", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_synth)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.fn(args, load_config(args.config))


if __name__ == "__main__":  # pragma: no cover
    main()
