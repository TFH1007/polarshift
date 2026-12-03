"""Analysis for the pilot: 3 subreddits x 8 one-week windows (April week and
election week of 2012, 2016, 2020, 2024), about 100 annotated replies per cell.

Every result is a share of replies with a 95% interval. Questions:
1. Overview: how common is each flag and each stance in each cell?
2. How people disagree: among disagreeing replies, the share giving reasons and insulting.
3. How people agree: among agreeing replies, the share of each agreement style.
4. Election weeks: election week minus the April week of the same year.
5. Change since 2012: each later year minus 2012.
6. Reply length: median words, and reason-giving adjusted to a fixed length mix.

A difference counts as clear only when its own 95% interval excludes 0. If it
includes 0, that means "no clear difference at this sample size", not "no difference".
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from polarshift.scoring import AGREE_STYLES, FLAGS

Z95 = 1.959964


# --------------------------------------------------------------------------------------------
# Intervals
# --------------------------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n.

    Better than the textbook p +/- 1.96*sqrt(p(1-p)/n) for small n or shares near 0 or 1,
    which is exactly the pilot situation (e.g. 3 dehumanizing replies out of 100).
    """
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def diff_ci(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference of two shares (p1 - p2) with Newcombe's 95% interval (built from Wilson)."""
    if n1 == 0 or n2 == 0:
        return (math.nan, math.nan, math.nan)
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_ci(k1, n1)
    l2, u2 = wilson_ci(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (d, lo, hi)


# --------------------------------------------------------------------------------------------
# Share tables
# --------------------------------------------------------------------------------------------
def share_table(df: pd.DataFrame, flags: Sequence[str], by: Sequence[str]) -> pd.DataFrame:
    """Long table: one row per group x flag, with n, k, share, ci_low, ci_high."""
    rows = []
    for key, g in df.groupby(list(by), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        n = len(g)
        for flag in flags:
            k = int(g[flag].sum())
            lo, hi = wilson_ci(k, n)
            rows.append(
                {
                    **dict(zip(by, key, strict=True)),
                    "measure": flag,
                    "n": n,
                    "k": k,
                    "share": k / n if n else math.nan,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return pd.DataFrame(rows)


def _with_stance_dummies(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(**{f"is_{s}": df["stance"] == s for s in ("agree", "disagree", "neither")})


def overview(df: pd.DataFrame) -> pd.DataFrame:
    """Share of ALL replies with each flag and each stance, per community x year x season."""
    measures = [*FLAGS, "is_agree", "is_disagree", "is_neither"]
    return share_table(_with_stance_dummies(df), measures, ["community", "year", "season"])


def disagreement(df: pd.DataFrame) -> pd.DataFrame:
    """Headline 1: among disagreeing replies, the share that give reasons and that insult."""
    sub = df[df["stance"] == "disagree"]
    return share_table(sub, ["reasons", "insults"], ["community", "year", "season"])


def agreement_styles(df: pd.DataFrame) -> pd.DataFrame:
    """Headline 2: among agreeing replies, the share of each agreement style, per year.

    Seasons are pooled because single cells of agreeing replies are small.
    """
    sub = df[df["stance"] == "agree"]
    sub = sub.assign(**{f"style_{s}": sub["agree_style"] == s for s in AGREE_STYLES})
    return share_table(sub, [f"style_{s}" for s in AGREE_STYLES], ["community", "year"])


# --------------------------------------------------------------------------------------------
# Comparisons
# --------------------------------------------------------------------------------------------
def _subset(df: pd.DataFrame, stance: str | None) -> pd.DataFrame:
    return df if stance is None else df[df["stance"] == stance]


def election_vs_spring(
    df: pd.DataFrame, flags: Sequence[str] = tuple(FLAGS), stance: str | None = None
) -> pd.DataFrame:
    """For every community x year x flag: election-season share minus spring share."""
    sub = _subset(df, stance)
    rows = []
    for (community, year), g in sub.groupby(["community", "year"], sort=True):
        e, s = g[g["season"] == "election"], g[g["season"] == "spring"]
        for flag in flags:
            d, lo, hi = diff_ci(int(e[flag].sum()), len(e), int(s[flag].sum()), len(s))
            rows.append(
                {
                    "community": community,
                    "year": year,
                    "measure": flag,
                    "subset": stance or "all",
                    "n_election": len(e),
                    "n_spring": len(s),
                    "election_share": e[flag].mean() if len(e) else math.nan,
                    "spring_share": s[flag].mean() if len(s) else math.nan,
                    "difference": d,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return pd.DataFrame(rows)


def change_since_baseline(
    df: pd.DataFrame,
    flags: Sequence[str] = tuple(FLAGS),
    stance: str | None = None,
    baseline_year: int = 2012,
) -> pd.DataFrame:
    """For every community x later year x flag: that year's share minus the baseline year's.

    Both seasons are pooled within a year.
    """
    sub = _subset(df, stance)
    rows = []
    for community, g in sub.groupby("community", sort=True):
        base = g[g["year"] == baseline_year]
        for year in sorted(y for y in g["year"].unique() if y != baseline_year):
            cur = g[g["year"] == year]
            for flag in flags:
                d, lo, hi = diff_ci(
                    int(cur[flag].sum()), len(cur), int(base[flag].sum()), len(base)
                )
                rows.append(
                    {
                        "community": community,
                        "year": int(year),
                        "measure": flag,
                        "subset": stance or "all",
                        "baseline_year": baseline_year,
                        "n": len(cur),
                        "n_baseline": len(base),
                        "difference": d,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Reply length
# --------------------------------------------------------------------------------------------
# Word-count bins for length adjustment: under 20, 20-50, 51-100, over 100 words.
LENGTH_BINS: tuple[float, ...] = (0, 19, 50, 100, math.inf)
LENGTH_BIN_LABELS: tuple[str, ...] = ("<20", "20-50", "51-100", ">100")


def word_count(text: pd.Series) -> pd.Series:
    return text.str.split().str.len()


def median_length(
    df: pd.DataFrame, by: Sequence[str], n_boot: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Median reply length in words per group, with a 95% percentile bootstrap interval."""
    rng = np.random.default_rng(seed)
    words = word_count(df["text"])
    rows = []
    for key, w in words.groupby([df[c] for c in by], sort=True):
        key = key if isinstance(key, tuple) else (key,)
        values = w.to_numpy()
        boot = np.median(rng.choice(values, size=(n_boot, len(values))), axis=1)
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "n": len(values),
                "median_words": float(np.median(values)),
                "ci_low": float(np.percentile(boot, 2.5)),
                "ci_high": float(np.percentile(boot, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def length_adjusted_share(df: pd.DataFrame, flag: str, by: Sequence[str]) -> pd.DataFrame:
    """Share of replies with a flag, adjusted to one fixed length mix (direct standardization).

    Replies are binned by word count (LENGTH_BINS). Within each group the flag's share is
    computed per bin, then averaged with the bin weights of the whole input (the pooled
    length mix), so every group is compared as if its replies had the same lengths.
    The 95% interval is Wilson's with an effective sample size,
    n_eff = p(1 - p) / Var(p_adjusted), where Var = sum of w^2 p_b(1 - p_b) / n_b.
    A group missing any length bin gets NaN.
    """
    bins = pd.cut(
        word_count(df["text"]), list(LENGTH_BINS), labels=list(LENGTH_BIN_LABELS), right=True
    )
    weights = bins.value_counts(normalize=True).reindex(list(LENGTH_BIN_LABELS))
    rows = []
    for key, g in df.assign(_bin=bins).groupby(list(by), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        per_bin = g.groupby("_bin", observed=False)[flag].agg(["mean", "size"])
        p_b, n_b = per_bin["mean"], per_bin["size"]
        if (n_b == 0).any():
            p, lo, hi = math.nan, math.nan, math.nan
        else:
            p = float((weights * p_b).sum())
            var = float((weights**2 * p_b * (1 - p_b) / n_b).sum())
            n_eff = p * (1 - p) / var if var > 0 else float(len(g))
            lo, hi = wilson_ci(p * n_eff, n_eff)
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "measure": flag,
                "n": len(g),
                "share_raw": float(g[flag].mean()),
                "share_adjusted": p,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows)


def clear(row: pd.Series) -> bool:
    """True when a difference's 95% interval excludes zero."""
    return bool(row["ci_low"] > 0 or row["ci_high"] < 0)


def run_all(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every table the report and the app need."""
    return {
        "overview": overview(df),
        "disagreement": disagreement(df),
        "agreement_styles": agreement_styles(df),
        "election_vs_spring": pd.concat(
            [election_vs_spring(df), election_vs_spring(df, ("reasons", "insults"), "disagree")],
            ignore_index=True,
        ),
        "change_since_2012": pd.concat(
            [
                change_since_baseline(df),
                change_since_baseline(df, ("reasons", "insults"), "disagree"),
            ],
            ignore_index=True,
        ),
    }
