"""From per-label judgements to simple yes/no flags per reply.

For every reply:
    reasons       = at least one reasoning label
    insults       = at least one insult label
    team_signals  = the team-signaling label
    goodwill      = the goodwill label
    stance        = agree | disagree | neither

Every result in the project is then a SHARE of replies with a flag, e.g. the share of
disagreeing replies in r/Conservative, 2016 election week, that contained an insult.
There is no blended score.

Works for both kinds of input:
* LLM or human labels: 0/1 per label and a ``stance`` string.
* Probabilities: a probability per label and ``stance_agree`` /
  ``stance_disagree`` / ``stance_neither`` probabilities. A probability of 0.5 or more
  counts as yes, and the most probable stance wins.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from polarshift.codebook import FAMILY_KEYS, STANCES

FLAGS = {
    "reasons": "reasoning",
    "insults": "insult",
    "team_signals": "team",
    "goodwill": "goodwill",
}
AGREE_STYLES = ("reasoned", "cheering", "warm", "attacking", "bare")
YES_THRESHOLD = 0.5  # a label value (0/1 or a probability) at or above this counts as yes


def _any_yes(
    df: pd.DataFrame, cols: tuple[str, ...], threshold: float = YES_THRESHOLD
) -> pd.Series:
    return (df[list(cols)].astype(float) >= threshold).any(axis=1)


def derive_stance(df: pd.DataFrame) -> pd.Series:
    """The ``stance`` column if complete, else the most probable stance_* probability."""
    prob_cols = [f"stance_{s}" for s in STANCES]
    if "stance" in df and df["stance"].notna().all():
        return df["stance"].astype(str)
    if set(prob_cols) <= set(df.columns):
        best = df[prob_cols].to_numpy().argmax(axis=1)
        return pd.Series(np.array(STANCES)[best], index=df.index)
    raise KeyError("need a 'stance' column or stance_agree/stance_disagree/stance_neither")


def score_replies(df: pd.DataFrame, political_only: bool = True) -> pd.DataFrame:
    """Add flag columns; drop failed annotations and (by default) off-topic replies."""
    out = df.copy()
    if "ok" in out:
        out = out[out["ok"].astype(bool)]
    if political_only and "is_political" in out:
        out = out[out["is_political"].astype(bool)]
    for flag, family in FLAGS.items():
        out[flag] = _any_yes(out, FAMILY_KEYS[family])
    out["stance"] = derive_stance(out)
    out["agree_style"] = agree_style(out)
    return out


def agree_style(df: pd.DataFrame) -> pd.Series:
    """For AGREEING replies, the style of agreement; empty for everything else.

    One style per reply, checked in this order so the categories never overlap:
    attacking (any insult) > reasoned (any reasoning) > cheering (team signaling) >
    warm (goodwill) > bare.
    Insult wins ties because "agrees by attacking the other side" is the behaviour the
    hypothesis is about; the order is reported with the results.
    """
    style = np.select(
        [df["insults"], df["reasons"], df["team_signals"], df["goodwill"]],
        ["attacking", "reasoned", "cheering", "warm"],
        default="bare",
    )
    return pd.Series(np.where(df["stance"] == "agree", style, ""), index=df.index)
