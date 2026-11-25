import numpy as np
import pandas as pd
import pytest

from polarshift.agreement import (
    agreement_report,
    bootstrap_kappa_ci,
    cohen_kappa,
    compare_runs,
    krippendorff_alpha_nominal,
    prf,
)
from polarshift.codebook import LABEL_KEYS


def test_cohen_kappa_hand_computed():
    # po = .75, pe = .5  ->  kappa = .5
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)


def test_kappa_perfect_and_chance():
    assert cohen_kappa([0, 1, 1, 0], [0, 1, 1, 0]) == 1.0
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, 5000), rng.integers(0, 2, 5000)
    assert abs(cohen_kappa(a, b)) < 0.05


def test_krippendorff_hand_computed():
    # coincidence: n0=5, n1=3, n=8, off-diagonal=2  ->  1 - 7*2/30
    data = np.array([[1, 1], [1, 0], [0, 0], [0, 0]], dtype=float)
    assert krippendorff_alpha_nominal(data) == pytest.approx(1 - 14 / 30)


def test_krippendorff_ignores_missing_and_singletons():
    data = np.array([[1, 1, np.nan], [0, 0, 0], [1, np.nan, np.nan]])
    assert krippendorff_alpha_nominal(data) == pytest.approx(1.0)


def test_prf():
    out = prf([1, 1, 0, 0], [1, 0, 1, 0])
    assert out["precision"] == 0.5 and out["recall"] == 0.5 and out["f1"] == 0.5


def _table(seed: int, n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            **{k: rng.integers(0, 2, n) for k in LABEL_KEYS},
            "stance": rng.choice(["agree", "disagree", "neither"], n),
        }
    )


def test_report_has_labels_macro_and_stance():
    gold = _table(1)
    rep = agreement_report(gold, gold.copy())
    assert list(rep["label"]) == [
        *LABEL_KEYS,
        "FLAG reasons",
        "FLAG insults",
        "FLAG team_signals",
        "FLAG goodwill",
        "MACRO",
        "stance",
    ]
    stance = rep[rep["label"] == "stance"].iloc[0]
    assert stance["accuracy"] == 1.0 and stance["cohen_kappa"] == 1.0
    assert stance["kappa_ci_low"] == stance["kappa_ci_high"] == 1.0
    ci = rep[rep["label"] != "MACRO"][["kappa_ci_low", "kappa_ci_high"]]
    assert ci.notna().all().all()


def _hand_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"id": str(i), **dict.fromkeys(LABEL_KEYS, 0), **r, "stance": "neither"}
            for i, r in enumerate(rows)
        ]
    )


def test_family_flags_on_hand_made_example():
    gold = _hand_table(
        [
            {"gives_reason": 1},
            {"qualified_claim": 1, "personal_insult": 1},
            {"contempt": 1},
            {},
        ]
    )
    cand = _hand_table(
        [
            {"genuine_question": 1},  # a different reasoning label: the flag still agrees
            {"contempt": 1},  # a different insult label: the flag still agrees
            {},
            {"goodwill": 1},
        ]
    )
    rep = agreement_report(gold, cand, n_boot=200).set_index("label")
    reasons = rep.loc["FLAG reasons"]  # gold: rows 0, 1   cand: row 0
    assert reasons["prevalence_a"] == 0.5 and reasons["prevalence_b"] == 0.25
    assert reasons["precision"] == 1.0 and reasons["recall"] == 0.5
    insults = rep.loc["FLAG insults"]  # gold: rows 1, 2   cand: row 1
    assert insults["prevalence_a"] == 0.5 and insults["prevalence_b"] == 0.25
    assert insults["recall"] == 0.5
    assert rep.loc["FLAG goodwill", "prevalence_b"] == 0.25
    assert rep.loc["FLAG goodwill", "support"] == 0
    # MACRO averages the per-label rows only, not the flags
    per_label = rep.loc[list(LABEL_KEYS), "cohen_kappa"]
    assert rep.loc["MACRO", "cohen_kappa"] == pytest.approx(per_label.mean())


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(4)
    a = rng.integers(0, 2, 150)
    b = np.where(rng.random(150) < 0.8, a, 1 - a)  # ~80% raw agreement
    low, high = bootstrap_kappa_ci(a, b)
    assert low < cohen_kappa(a, b) < high
    assert low > 0.0 and high < 1.0
    assert bootstrap_kappa_ci(a, b) == (low, high)  # seeded, so reproducible


def test_failed_annotations_are_excluded():
    gold = _table(1)
    cand = gold.assign(ok=[False] * 10 + [True] * 50)
    assert agreement_report(gold, cand)["n"].iloc[0] == 50


def test_compare_runs_ranks_better_run_higher():
    gold = _table(1)
    noisy = _table(2)
    summary = compare_runs(
        {"perfect": agreement_report(gold, gold), "random": agreement_report(gold, noisy)}
    ).set_index("run")
    assert (
        summary.loc["perfect", "labels_macro_kappa"] > summary.loc["random", "labels_macro_kappa"]
    )
    assert summary.loc["perfect", "stance_accuracy"] == 1.0
    assert summary.loc["perfect", "flag_reasons_kappa"] == 1.0
    assert summary.loc["perfect", "flag_insults_kappa"] == 1.0
    random = summary.loc["random"]
    assert random["stance_kappa_ci_low"] <= random["stance_kappa"] <= random["stance_kappa_ci_high"]


def test_probabilities_are_read_with_the_scoring_threshold():
    gold = _hand_table([{"contempt": 1}, {"gives_reason": 1}, {}])
    probs = gold.copy()
    probs[list(LABEL_KEYS)] = 0.3  # below 0.5: no
    probs.loc[0, "contempt"] = 0.8  # at or above 0.5: yes
    probs.loc[1, "gives_reason"] = 0.5
    rep = agreement_report(gold, probs, n_boot=200).set_index("label")
    assert rep.loc["contempt", "cohen_kappa"] == 1.0
    assert rep.loc["gives_reason", "prevalence_b"] == pytest.approx(1 / 3)
    assert rep.loc["FLAG insults", "cohen_kappa"] == 1.0
    assert rep.loc["FLAG goodwill", "prevalence_b"] == 0.0  # 0.3 everywhere -> no


def test_stance_probabilities_still_give_a_stance_row():
    gold = _table(1)
    dist = gold.drop(columns="stance")
    for s in ("agree", "disagree", "neither"):
        dist[f"stance_{s}"] = np.where(gold["stance"] == s, 0.7, 0.15)
    rep = agreement_report(gold, dist, n_boot=200)
    stance = rep[rep["label"] == "stance"].iloc[0]
    assert stance["accuracy"] == 1.0 and stance["cohen_kappa"] == 1.0
