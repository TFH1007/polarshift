"""The PolarShift annotation codebook.

Every label is defined once here and used by the LLM prompt, the scoring layer and the
docs. When changing a definition, bump ``CODEBOOK_VERSION`` so
cached annotations made under the old definition are not reused.

Two kinds of judgement are made for every reply:

1. Seven yes/no LABELS in four families: reasoning, insult, team signaling and goodwill.
2. One STANCE toward the parent comment: agree, disagree or neither.
"""

from __future__ import annotations

from dataclasses import dataclass

CODEBOOK_VERSION = "3.1.0"

FAMILIES: tuple[str, ...] = ("reasoning", "insult", "team", "goodwill")


@dataclass(frozen=True)
class Label:
    key: str
    family: str
    name: str
    definition: str
    positive_example: str
    negative_example: str


LABELS: tuple[Label, ...] = (
    # ---- Reasoning family: engaging with substance -----------------------------------------
    Label(
        key="gives_reason",
        family="reasoning",
        name="Gives a reason",
        definition=(
            "Supports a position with a reason, fact, data, source, correction, or "
            "counter-argument, including a rhetorical question that makes a real point ('And "
            "what happens when turnout drops?'). Bare assertions ('That's wrong.') and personal "
            "anecdotes do not count. A single short fact, correction, or counter-example "
            "counts."
        ),
        positive_example=(
            "That won't work: the CBO estimates it adds $1.5 trillion to the deficit."
        ),
        negative_example="That's just wrong and you know it.",
    ),
    Label(
        key="qualified_claim",
        family="reasoning",
        name="Qualified / hedged claim",
        definition=(
            "Softens or limits the reply's OWN claim: concessions ('fair point', 'you're right "
            "that...'), hedges ('I think', 'probably', 'correct me if I'm wrong'), or scope "
            "limits ('in most cases'). A hedge attached to an insult does not count ('I think "
            "you're an idiot'). Concessions of the form 'yes, ... but' count."
        ),
        positive_example=("I could be wrong, but I think turnout matters less than people assume."),
        negative_example="I think you're all brainwashed, period.",
    ),
    Label(
        key="genuine_question",
        family="reasoning",
        name="Genuine question",
        definition=(
            "Sincerely asks for information, clarification, or the other person's reasoning, "
            "and could be answered in good faith. A condescending question is contempt; a "
            "question that is really an argument is gives_reason. If unsure, mark neither."
        ),
        positive_example="How would that be funded without raising payroll taxes?",
        negative_example="Do you even read before you vote?",
    ),
    # ---- Insult family: attacking people, groups or ideas instead of arguing ---------------
    Label(
        key="personal_insult",
        family="insult",
        name="Personal insult",
        definition=(
            "Insults, name-calls, or demeans a specific person, either the other commenter or "
            "a named public figure ('idiot', 'delusional', 'manchild', 'you're not very well "
            "read'), rather than addressing what they said or did. Harsh criticism of someone's "
            "actions or record does not count. Condescension without insulting words is "
            "contempt, not personal_insult."
        ),
        positive_example="You're completely delusional, and your favorite senator is a clown.",
        negative_example="The senator broke his campaign promise on taxes, and that matters.",
    ),
    Label(
        key="contempt",
        family="insult",
        name="Contempt for a group, idea, or policy",
        definition=(
            "Mocks, disparages, or attacks a political GROUP, IDEA, or POLICY: insults toward a "
            "party or its supporters, sarcastic mockery ('Oh sure, because that always works'), "
            "disparaging words for an idea ('stupid', 'ridiculous', 'idiotic'), condescending "
            "questions ('Do you have an actual point?'), and dehumanizing language (comparing "
            "people to animals, vermin, or disease, or wishing harm on them). Plain disagreement "
            "or criticism without mocking or disparaging language does not count. Crude or "
            "disparaging words aimed at a group's conduct count ('the crap these people are "
            "pulling')."
        ),
        positive_example=("Oh sure, because cutting taxes always pays for itself. Brilliant plan."),
        negative_example=("I don't think this policy would work, because it ignores rural voters."),
    ),
    # ---- Team-signaling family: displaying loyalty, us versus them --------------------------
    Label(
        key="ingroup_signaling",
        family="team",
        name="Team signaling",
        definition=(
            "Expresses loyalty to or pride in one's own political side (slogans, team "
            "cheering, 'our side', 'we're winning') without advancing an argument. If it also "
            "attacks the other side, mark contempt too."
        ),
        positive_example="Let's go, our side is taking it all back this November!!",
        negative_example=(
            "I usually vote with my party, but this candidate's housing plan worries me."
        ),
    ),
    # ---- Goodwill family: warmth toward the other person or side ---------------------------
    Label(
        key="goodwill",
        family="goodwill",
        name="Goodwill",
        definition=(
            "Expresses warmth, thanks, respect, or good wishes toward another commenter or "
            "toward people on the other side ('thanks, good point', 'love from across the "
            "aisle', 'glad to have you here'). Politeness markers alone ('please') do not count. "
            "Agreeing alone ('I agree', 'exactly') is not goodwill; agreement is captured by "
            "stance."
        ),
        positive_example=(
            "Love from across the aisle. We disagree, but you're still my countrymen."
        ),
        negative_example="Please read the article before commenting.",
    ),
)

LABEL_KEYS: tuple[str, ...] = tuple(lbl.key for lbl in LABELS)
REASONING_KEYS: tuple[str, ...] = tuple(lbl.key for lbl in LABELS if lbl.family == "reasoning")
INSULT_KEYS: tuple[str, ...] = tuple(lbl.key for lbl in LABELS if lbl.family == "insult")
TEAM_KEYS: tuple[str, ...] = tuple(lbl.key for lbl in LABELS if lbl.family == "team")
GOODWILL_KEYS: tuple[str, ...] = tuple(lbl.key for lbl in LABELS if lbl.family == "goodwill")
FAMILY_KEYS: dict[str, tuple[str, ...]] = {
    "reasoning": REASONING_KEYS,
    "insult": INSULT_KEYS,
    "team": TEAM_KEYS,
    "goodwill": GOODWILL_KEYS,
}

# ---- Stance toward the parent comment ------------------------------------------------------
STANCES: tuple[str, ...] = ("agree", "disagree", "neither")
STANCE_DEFINITIONS: dict[str, str] = {
    "agree": "The reply supports, affirms or builds on what the parent comment said. "
    "Adding further examples or reasons that support the parent counts as agree.",
    "disagree": "The reply rejects, contradicts or argues against what the parent comment said. "
    "Correcting a factual claim in the parent counts as disagree.",
    "neither": "The reply changes topic, jokes, asks for a source without taking a side, "
    "or its position toward the parent is unclear.",
}


def render_codebook() -> str:
    """Render the codebook as plain text for prompts and docs."""
    lines: list[str] = []
    titles = {
        "reasoning": "REASONING",
        "insult": "INSULT",
        "team": "TEAM SIGNALING",
        "goodwill": "GOODWILL",
    }
    for family in FAMILIES:
        lines.append(f"## {titles[family]} labels (0 or 1 each)")
        for lbl in (x for x in LABELS if x.family == family):
            lines.append(f"- {lbl.key}: {lbl.definition}")
            lines.append(f"    + YES: {lbl.positive_example}")
            lines.append(f"    - NO:  {lbl.negative_example}")
        lines.append("")
    lines.append("## STANCE toward the parent comment (pick exactly one)")
    for stance, definition in STANCE_DEFINITIONS.items():
        lines.append(f"- {stance}: {definition}")
    return "\n".join(lines).strip()
