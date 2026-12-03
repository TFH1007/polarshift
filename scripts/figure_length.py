"""Figure 1: reason-giving fell because replies got shorter.

Left: median reply length per subreddit (95% bootstrap interval on the median).
Right, pooled across subreddits: share of replies giving reasons, raw and adjusted to the
pooled length mix, and share containing insults (95% Wilson intervals).

    python scripts/figure_length.py [data/scored.parquet] [--out-dir results/figures]

Writes fig1_length.png (light), fig1_length_dark.png (dark) and results/length.csv
(the numbers behind both panels). Requires ``pip install 'polarshift[figures]'``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from polarshift.analysis import length_adjusted_share, median_length, share_table  # noqa: E402

TITLE = "Political Reddit didn't get meaner. It got shorter."
COMMUNITIES = {
    "politics": "r/politics",
    "conservative": "r/Conservative",
    "politicaldiscussion": "r/PoliticalDiscussion",
}
MARKERS = {"politics": "o", "conservative": "s", "politicaldiscussion": "^"}

THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "reasons": "#257de0",
        "insults": "#f47230",
        # Communities are told apart by lightness and marker, so blue/orange stay reserved
        # for the measures in the right panel.
        "communities": {
            "politics": "#191919",
            "conservative": "#5c5c5c",
            "politicaldiscussion": "#9a9a9a",
        },
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "reasons": "#338ced",
        "insults": "#e76624",
        "communities": {
            "politics": "#efefef",
            "conservative": "#b0b0b0",
            "politicaldiscussion": "#767676",
        },
    },
}


def build_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Left-panel and right-panel numbers per year (April and election weeks pooled)."""
    lengths = median_length(df, ["community", "year"])
    adjusted = length_adjusted_share(df, "reasons", ["year"])
    raw = share_table(df, ["reasons", "insults"], ["year"])
    shares = pd.concat(
        [
            raw.assign(series=raw["measure"].map({"reasons": "reasons_raw", "insults": "insults"})),
            adjusted.rename(columns={"share_adjusted": "share"}).assign(series="reasons_adjusted"),
        ],
        ignore_index=True,
    )[["series", "year", "n", "share", "ci_low", "ci_high"]]
    return lengths.sort_values("year"), shares.sort_values("year")


def _spread(ys: list[float], gap: float) -> list[float]:
    """Nudge end-label positions apart so no two sit closer than ``gap``."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:], strict=False):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def _end_labels(ax, items, gap: float, theme: dict) -> None:
    """items: (x_last, y_last, text, color). Text sits right of the line's last point."""
    ys = _spread([y for _, y, _, _ in items], gap)
    for (x, y, text, color), y_text in zip(items, ys, strict=True):
        ax.plot([x + 0.25, x + 0.6], [y, y_text], color=color, lw=1, alpha=0.6, clip_on=False)
        ax.text(x + 0.75, y_text, text, va="center", ha="left", color=theme["ink"], fontsize=12.5)


def _style_axis(ax, theme: dict) -> None:
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["axis"])
    ax.grid(axis="y", color=theme["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=theme["ink2"], labelsize=12, length=0)
    ax.set_xticks([2012, 2016, 2020, 2024], ["2012", "2016", "2020", "2024"])
    ax.set_xlim(2011.4, 2024.6)


def draw(lengths: pd.DataFrame, shares: pd.DataFrame, theme: dict, path: Path) -> None:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5.8), sharex=True, gridspec_kw={"wspace": 0.62}
    )
    fig.patch.set_facecolor(theme["surface"])

    # ---- Left: replies got shorter -------------------------------------------------------
    labels = []
    for key, name in COMMUNITIES.items():
        g = lengths[lengths["community"] == key]
        color = theme["communities"][key]
        left.fill_between(g["year"], g["ci_low"], g["ci_high"], color=color, alpha=0.12, lw=0)
        left.plot(g["year"], g["median_words"], color=color, lw=2, marker=MARKERS[key], ms=6.5)
        labels.append((g["year"].iloc[-1], g["median_words"].iloc[-1], name, color))
    _end_labels(left, labels, gap=3.2, theme=theme)
    _style_axis(left, theme)
    left.set_ylim(0, 62)
    left.set_ylabel("Median reply length (words)", color=theme["ink2"], fontsize=12.5)
    left.set_title("Replies got shorter", loc="left", color=theme["ink"], fontsize=15, pad=10)

    # ---- Right: the drop is about length, not tone ---------------------------------------
    series = {
        "reasons_raw": ("Reasons (raw)", theme["reasons"], "-", 0.16),
        "reasons_adjusted": ("Reasons\n(length-adjusted)", theme["reasons"], "--", 0.08),
        "insults": ("Insults", theme["insults"], "-", 0.16),
    }
    labels = []
    for key, (name, color, style, alpha) in series.items():
        g = shares[shares["series"] == key]
        pct = 100 * g[["share", "ci_low", "ci_high"]]
        right.fill_between(g["year"], pct["ci_low"], pct["ci_high"], color=color, alpha=alpha, lw=0)
        right.plot(g["year"], pct["share"], color=color, lw=2.2, ls=style, marker="o", ms=5)
        labels.append((g["year"].iloc[-1], pct["share"].iloc[-1], name, color))
    _end_labels(right, labels, gap=5.5, theme=theme)
    _style_axis(right, theme)
    right.set_ylim(0, 55)
    right.set_ylabel("Share of replies (%)", color=theme["ink2"], fontsize=12.5)
    right.set_title(
        "The drop is about length, not tone", loc="left", color=theme["ink"], fontsize=15, pad=10
    )

    fig.suptitle(TITLE, x=0.06, y=0.995, ha="left", fontsize=19, weight="bold", color=theme["ink"])
    fig.text(
        0.06,
        0.015,
        "Each year pools an April week and the election week. Bands: 95% intervals.",
        color=theme["ink2"],
        fontsize=11,
    )
    fig.subplots_adjust(left=0.06, right=0.84, top=0.84, bottom=0.12)
    fig.savefig(path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scored", nargs="?", default="data/scored.parquet")
    ap.add_argument("--out-dir", default="results/figures")
    a = ap.parse_args()

    df = pd.read_parquet(a.scored)
    lengths, shares = build_tables(df)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [
            lengths.assign(panel="median_words").rename(columns={"median_words": "value"}),
            shares.assign(panel="share").rename(columns={"share": "value"}),
        ],
        ignore_index=True,
    ).to_csv("results/length.csv", index=False)
    draw(lengths, shares, THEMES["light"], out / "fig1_length.png")
    draw(lengths, shares, THEMES["dark"], out / "fig1_length_dark.png")
    print(f"wrote {out}/fig1_length.png, {out}/fig1_length_dark.png, results/length.csv")


if __name__ == "__main__":
    main()
