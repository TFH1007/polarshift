"""Scoring and analysis, including method validation on synthetic data with planted effects."""

import pandas as pd
import pytest

from polarshift.analysis import (
    agreement_styles,
    change_since_baseline,
    diff_ci,
    disagreement,
    election_vs_spring,
    length_adjusted_share,
    median_length,
    overview,
    run_all,
    wilson_ci,
)
from polarshift.codebook import LABEL_KEYS
from polarshift.scoring import score_replies
from polarshift.synthetic import make_replies


def _row(stance="agree", **labels):
    return {
        "text": "x",
        "is_political": True,
        "ok": True,
        "stance": stance,
        **dict.fromkeys(LABEL_KEYS, 0),
        **labels,
    }


# ---- scoring -------------------------------------------------------------------------------
def test_flags_from_hard_labels():
    df = score_replies(
        pd.DataFrame(
            [
                _row(gives_reason=1),
                _row(contempt=1),
                _row(ingroup_signaling=1),
                _row(goodwill=1),
                _row(),
            ]
        )
    )
    assert list(df["reasons"]) == [True, False, False, False, False]
    assert list(df["insults"]) == [False, True, False, False, False]
    assert list(df["team_signals"]) == [False, False, True, False, False]
    assert list(df["goodwill"]) == [False, False, False, True, False]


def test_agree_styles_priority_and_only_for_agreement():
    rows = [
        _row(gives_reason=1, contempt=1),  # insult wins over reasoned
        _row(gives_reason=1, goodwill=1),  # reasoned wins over warm
        _row(ingroup_signaling=1, goodwill=1),  # cheering wins over warm
        _row(),
        _row("disagree", gives_reason=1),
    ]
    styles = list(score_replies(pd.DataFrame(rows))["agree_style"])
    assert styles == ["attacking", "reasoned", "cheering", "bare", ""]


def test_goodwill_only_agreement_is_warm():
    rows = [_row(goodwill=1), _row("disagree", goodwill=1)]
    assert list(score_replies(pd.DataFrame(rows))["agree_style"]) == ["warm", ""]


def test_flags_from_probabilities():
    row = {
        **dict.fromkeys(LABEL_KEYS, 0.1),
        "gives_reason": 0.8,
        "text": "x",
        "is_political": True,
        "stance_agree": 0.2,
        "stance_disagree": 0.7,
        "stance_neither": 0.1,
    }
    df = score_replies(pd.DataFrame([row]))
    assert df["reasons"].iloc[0] and not df["insults"].iloc[0]
    assert df["stance"].iloc[0] == "disagree"


def test_failed_and_offtopic_are_dropped():
    rows = [_row(), {**_row(), "ok": False}, {**_row(), "is_political": False}]
    assert len(score_replies(pd.DataFrame(rows))) == 1


# ---- intervals -----------------------------------------------------------------------------
def test_wilson_contains_share_and_stays_in_bounds():
    lo, hi = wilson_ci(3, 100)
    assert 0 <= lo < 0.03 < hi <= 1
    assert wilson_ci(0, 50)[0] == 0.0


def test_diff_ci_sign():
    d, lo, hi = diff_ci(40, 100, 10, 100)
    assert d == pytest.approx(0.3) and lo > 0
    d, lo, hi = diff_ci(10, 100, 11, 100)
    assert lo < 0 < hi


# ---- tables --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def planted():
    return score_replies(
        make_replies(per_cell=400, insult_change_per_cycle=0.05, election_insult_bump=0.10, seed=1)
    )


@pytest.fixture(scope="module")
def null():
    return score_replies(
        make_replies(
            per_cell=400, insult_change_per_cycle=0.0, reasoning_change_per_cycle=0.0, seed=2
        )
    )


def test_overview_shape(planted):
    ov = overview(planted)
    assert set(ov["measure"]) >= {"reasons", "insults", "team_signals", "goodwill", "is_agree"}
    assert len(ov) == 3 * 8 * 7  # communities x windows x measures
    assert (ov["ci_low"] <= ov["share"]).all() and (ov["share"] <= ov["ci_high"]).all()


def test_disagreement_uses_only_disagreeing_replies(planted):
    d = disagreement(planted)
    expected = (
        (planted["stance"] == "disagree")
        .groupby([planted["community"], planted["year"], planted["season"]])
        .sum()
    )
    assert d.groupby(["community", "year", "season"])["n"].first().tolist() == expected.tolist()


def test_agreement_style_shares_sum_to_one(planted):
    a = agreement_styles(planted)
    sums = a.groupby(["community", "year"])["share"].sum()
    assert sums.round(9).eq(1.0).all()


def test_planted_election_bump_is_found(planted):
    e = election_vs_spring(planted, ["insults"])
    assert (e["difference"] > 0).all()
    assert (e["ci_low"] > 0).mean() >= 0.75  # most cells clearly detect a +10 point bump


def test_planted_trend_is_found(planted):
    c = change_since_baseline(planted, ["insults"])
    c2024 = c[c["year"] == 2024]
    assert (c2024["ci_low"] > 0).all()  # +15 points by 2024


def test_no_false_alarms_under_null(null):
    c = change_since_baseline(null, ["insults", "reasons"])
    false_alarms = ((c["ci_low"] > 0) | (c["ci_high"] < 0)).mean()
    assert false_alarms <= 0.2  # 95% intervals: expect ~5%, allow slack for 18 tests


def test_run_all_tables(planted):
    assert set(run_all(planted)) == {
        "overview",
        "disagreement",
        "agreement_styles",
        "election_vs_spring",
        "change_since_2012",
    }


# ---- reply length --------------------------------------------------------------------------
def _words(n: int) -> str:
    return " ".join(["w"] * n)


def test_length_adjustment_removes_a_pure_length_effect():
    # Reasons depend only on length; year 2 has more short replies, so its raw share is lower.
    # After adjusting to one length mix, both years have the same share.
    rows = []
    for year, n_short in ((1, 20), (2, 60)):
        rows += [{"year": year, "text": _words(10), "reasons": i % 5 == 0} for i in range(n_short)]
        for n in (30, 70, 150):
            rows += [{"year": year, "text": _words(n), "reasons": i % 5 != 0} for i in range(20)]
    out = length_adjusted_share(pd.DataFrame(rows), "reasons", ["year"]).set_index("year")
    assert out.loc[2, "share_raw"] < out.loc[1, "share_raw"]
    assert out.loc[1, "share_adjusted"] == pytest.approx(out.loc[2, "share_adjusted"])
    assert (out["ci_low"] < out["share_adjusted"]).all()
    assert (out["share_adjusted"] < out["ci_high"]).all()


def test_length_adjustment_needs_every_bin():
    df = pd.DataFrame({"g": ["a"] * 4, "text": [_words(10)] * 4, "reasons": [1, 0, 1, 0]})
    assert length_adjusted_share(df, "reasons", ["g"])["share_adjusted"].isna().all()


def test_median_length_with_interval():
    df = pd.DataFrame({"g": ["a"] * 5, "text": [_words(n) for n in (5, 10, 15, 20, 25)]})
    row = median_length(df, ["g"], n_boot=200).iloc[0]
    assert row["median_words"] == 15
    assert row["ci_low"] <= 15 <= row["ci_high"]
