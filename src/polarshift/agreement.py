"""Measure how well the AI's labels match my hand labels.

For each label, each family flag (e.g. "any insult label") and stance, this computes
Cohen's kappa, Krippendorff's alpha, and precision / recall / F1. Every kappa gets a
bootstrap 95% confidence interval, because with 75 test replies the uncertainty is large.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from polarshift.codebook import LABEL_KEYS, STANCES
from polarshift.scoring import FAMILY_KEYS, FLAGS, YES_THRESHOLD, derive_stance


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    if a_arr.shape != b_arr.shape or a_arr.size == 0:
        raise ValueError("inputs must be non-empty and the same length")
    cats = np.union1d(a_arr, b_arr)
    po = float(np.mean(a_arr == b_arr))
    pe = float(sum(np.mean(a_arr == c) * np.mean(b_arr == c) for c in cats))
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def bootstrap_kappa_ci(
    a: Sequence[int], b: Sequence[int], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for Cohen's kappa, resampling rows with replacement.

    Resampled rows keep each (a, b) pair together. A resample where both coders use a
    single category is scored the same way as ``cohen_kappa`` scores it.
    """
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    if a_arr.shape != b_arr.shape or a_arr.size == 0:
        raise ValueError("inputs must be non-empty and the same length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a_arr.size, size=(n_boot, a_arr.size))
    ra, rb = a_arr[idx], b_arr[idx]
    po = (ra == rb).mean(axis=1)
    pe = sum((ra == c).mean(axis=1) * (rb == c).mean(axis=1) for c in np.union1d(a_arr, b_arr))
    with np.errstate(divide="ignore", invalid="ignore"):
        kappas = np.where(pe == 1.0, np.where(po == 1.0, 1.0, 0.0), (po - pe) / (1.0 - pe))
    low, high = np.percentile(kappas, [2.5, 97.5])
    return float(low), float(high)


def krippendorff_alpha_nominal(data: np.ndarray) -> float:
    """Krippendorff's alpha for nominal data.

    ``data`` is (units x coders); ``np.nan`` marks a missing judgement.
    """
    data = np.asarray(data, dtype=float)
    values = np.unique(data[~np.isnan(data)])
    if values.size <= 1:
        return 1.0
    idx = {v: i for i, v in enumerate(values)}
    o = np.zeros((values.size, values.size))
    for unit in data:
        vals = unit[~np.isnan(unit)]
        m = vals.size
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[idx[vals[i]], idx[vals[j]]] += 1.0 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    disagree_obs = o.sum() - np.trace(o)
    disagree_exp = (n_c.sum() ** 2 - (n_c**2).sum()) / (n - 1)
    if disagree_exp == 0:
        return 1.0
    return float(1.0 - disagree_obs / disagree_exp)


def prf(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    t, p = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    tp = float((t & p).sum())
    fp = float((~t & p).sum())
    fn = float((t & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": int(t.sum())}


def _with_stance(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``stance`` column from stance probabilities when the table has none."""
    if "stance" in df or not {f"stance_{s}" for s in STANCES} <= set(df.columns):
        return df
    return df.assign(stance=derive_stance(df))


def agreement_report(
    a: pd.DataFrame,
    b: pd.DataFrame,
    labels: Sequence[str] = LABEL_KEYS,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Per-label agreement between two annotation tables aligned on ``id``.

    Treat ``a`` as the reference (your gold labels) when reading precision/recall/F1.
    Rows, in order:
    * one per yes/no label;
    * one per family flag (``FLAG insults`` etc.): 1 if any label in the family is 1, built
      the same way on both tables. Only families whose labels are all in ``labels``;
    * MACRO, the mean over the per-label rows only (flags are not double-counted);
    * ``stance`` (3 categories, so it reports accuracy and kappa instead of precision/recall).
    Every row except MACRO has ``kappa_ci_low`` / ``kappa_ci_high``, a bootstrap 95% CI.
    Replies the candidate failed to annotate (``ok`` is False) are excluded and counted.

    Either table may hold hard 0/1 labels or probabilities: a value of
    ``YES_THRESHOLD`` (0.5) or more counts as yes, the same rule as scoring. A table with no
    ``stance`` column but stance_agree/_disagree/_neither probabilities gets its most probable
    stance, so it still gets a stance row.
    """
    if "ok" in b:
        b = b[b["ok"].astype(bool)]
    a, b = _with_stance(a), _with_stance(b)
    cols = ["id", *labels, *(["stance"] if "stance" in a and "stance" in b else [])]
    merged = a[cols].merge(b[cols], on="id", suffixes=("_a", "_b"))

    def yes_no_row(name: str, ya: pd.Series, yb: pd.Series) -> dict:
        low, high = bootstrap_kappa_ci(ya, yb, n_boot=n_boot, seed=seed)
        return {
            "label": name,
            "n": len(merged),
            "prevalence_a": float(ya.mean()),
            "prevalence_b": float(yb.mean()),
            "cohen_kappa": cohen_kappa(ya, yb),
            "kappa_ci_low": low,
            "kappa_ci_high": high,
            "kripp_alpha": krippendorff_alpha_nominal(np.column_stack([ya, yb])),
            **prf(ya, yb),
        }

    as_int = {
        f"{lbl}_{s}": (merged[f"{lbl}_{s}"].astype(float) >= YES_THRESHOLD).astype(int)
        for lbl in labels
        for s in "ab"
    }
    rows = [yes_no_row(lbl, as_int[f"{lbl}_a"], as_int[f"{lbl}_b"]) for lbl in labels]
    macro = pd.DataFrame(rows)[["cohen_kappa", "kripp_alpha", "precision", "recall", "f1"]].mean()
    for flag, family in FLAGS.items():
        keys = FAMILY_KEYS[family]
        if not set(keys) <= set(labels):
            continue
        fa, fb = (
            pd.concat([as_int[f"{k}_{s}"] for k in keys], axis=1).eq(1).any(axis=1).astype(int)
            for s in "ab"
        )
        rows.append(yes_no_row(f"FLAG {flag}", fa, fb))
    rows.append({"label": "MACRO", "n": len(merged), **macro.to_dict()})
    if "stance_a" in merged:
        sa, sb = merged["stance_a"].astype(str), merged["stance_b"].astype(str)
        codes = {s: i for i, s in enumerate(sorted(set(sa) | set(sb)))}
        ca, cb = sa.map(codes).to_numpy(), sb.map(codes).to_numpy()
        low, high = bootstrap_kappa_ci(ca, cb, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "label": "stance",
                "n": len(merged),
                "cohen_kappa": cohen_kappa(ca, cb),
                "kappa_ci_low": low,
                "kappa_ci_high": high,
                "kripp_alpha": krippendorff_alpha_nominal(np.column_stack([ca, cb]).astype(float)),
                "accuracy": float((sa == sb).mean()),
            }
        )
    return pd.DataFrame(rows)


def compare_runs(reports: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One summary row per run (e.g. zero-shot vs RAG, or 7B vs 14B model)."""
    rows = []
    for name, rep in reports.items():
        by_label = rep.set_index("label")

        def get(label: str, col: str, table: pd.DataFrame = by_label) -> float:
            if label in table.index and col in table.columns:
                return float(table.at[label, col])
            return float("nan")

        rows.append(
            {
                "run": name,
                "n": int(by_label.at["MACRO", "n"]),
                "labels_macro_kappa": get("MACRO", "cohen_kappa"),
                "labels_macro_f1": get("MACRO", "f1"),
                "flag_reasons_kappa": get("FLAG reasons", "cohen_kappa"),
                "flag_insults_kappa": get("FLAG insults", "cohen_kappa"),
                "stance_kappa": get("stance", "cohen_kappa"),
                "stance_kappa_ci_low": get("stance", "kappa_ci_low"),
                "stance_kappa_ci_high": get("stance", "kappa_ci_high"),
                "stance_accuracy": get("stance", "accuracy"),
            }
        )
    return pd.DataFrame(rows)
