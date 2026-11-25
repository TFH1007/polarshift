"""Synthetic labeled replies with KNOWN planted effects.

Used for two things only, and never presented as findings:
1. Method validation: can the analysis recover an effect we planted on purpose, and does it
   stay quiet when nothing was planted?
2. A placeholder dataset so the demo app and tests run before real data exists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from polarshift.codebook import GOODWILL_KEYS, INSULT_KEYS, LABEL_KEYS, REASONING_KEYS, TEAM_KEYS

YEARS = (2012, 2016, 2020, 2024)
SEASONS = {"spring": (3, 5), "election": (9, 11)}  # first and last month

_TEXT = {
    "reasons": "I see your point, but the CBO numbers suggest otherwise. How would you fund it?",
    "insults": "Typical of these people. Do you even read before you vote?",
    "team_signals": "Our side is winning this time. Let's go!",
    "goodwill": "Fair enough, thanks for the link.",
    "none": "I saw the same headline this morning.",
}


def make_replies(
    per_cell: int = 300,
    communities: tuple[str, ...] = ("politicaldiscussion", "conservative", "liberal"),
    insult_base: float = 0.12,
    insult_change_per_cycle: float = 0.03,  # added every 4-year election cycle after 2012
    reasoning_base: float = 0.35,
    reasoning_change_per_cycle: float = -0.03,
    team_base: float = 0.08,
    goodwill_base: float = 0.06,
    election_insult_bump: float = 0.0,  # extra insult share during election seasons
    seed: int = 0,
) -> pd.DataFrame:
    """Labeled replies for every community x year x season cell, with planted effects."""
    rng = np.random.default_rng(seed)
    rows = []
    for community in communities:
        one_sided = community in ("conservative", "liberal")
        p_agree, p_disagree = (0.6, 0.2) if one_sided else (0.3, 0.5)
        for year in YEARS:
            cycles = (year - YEARS[0]) // 4
            for season, (m0, m1) in SEASONS.items():
                bump = election_insult_bump if season == "election" else 0.0
                p_ins = np.clip(insult_base + insult_change_per_cycle * cycles + bump, 0, 1)
                p_rea = np.clip(reasoning_base + reasoning_change_per_cycle * cycles, 0, 1)
                for _ in range(per_cell):
                    stance = rng.choice(
                        ["agree", "disagree", "neither"],
                        p=[p_agree, p_disagree, 1 - p_agree - p_disagree],
                    )
                    flags = {
                        "insults": rng.random() < p_ins,
                        "reasons": rng.random() < p_rea,
                        "team_signals": rng.random() < team_base,
                        "goodwill": rng.random() < goodwill_base,
                    }
                    labels = dict.fromkeys(LABEL_KEYS, 0)
                    for flag, keys in (
                        ("insults", INSULT_KEYS),
                        ("reasons", REASONING_KEYS),
                        ("team_signals", TEAM_KEYS),
                        ("goodwill", GOODWILL_KEYS),
                    ):
                        if flags[flag]:
                            labels[str(rng.choice(keys))] = 1
                    first = next((f for f, on in flags.items() if on), "none")
                    month = int(rng.integers(m0, m1 + 1))
                    ts = pd.Timestamp(
                        year=year, month=month, day=int(rng.integers(1, 28)), tz="UTC"
                    )
                    rows.append(
                        {
                            "id": f"s{len(rows)}",
                            "text": _TEXT[first],
                            "timestamp": ts,
                            "community": community,
                            "window": f"{year}-{season}",
                            "year": year,
                            "season": season,
                            "parent_id": f"p{len(rows)}",
                            "parent_text": "The new bill is a good idea.",
                            "author": None,
                            "score": None,
                            "is_political": True,
                            "ok": True,
                            **labels,
                            "stance": str(stance),
                        }
                    )
    return pd.DataFrame(rows)
