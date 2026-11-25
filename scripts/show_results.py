import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)


def pct(x):
    return f"{x * 100:.0f}%"


# 1. Headline 1: among disagreeing replies, the share giving reasons / insulting
d = pd.read_csv("results/disagreement.csv")
d["value"] = d.apply(lambda r: f"{pct(r.share)} ({pct(r.ci_low)}-{pct(r.ci_high)})", axis=1)
for measure in ["reasons", "insults"]:
    sub = d[d["measure"] == measure]
    table = sub.pivot_table(
        index=["community", "season"], columns="year", values="value", aggfunc="first"
    )
    print(f"\n=== Disagreeing replies that give {measure}: share (95% range) ===")
    print(table.to_string())

counts = d[d["measure"] == "reasons"].pivot_table(
    index=["community", "season"], columns="year", values="n", aggfunc="first"
)
print("\n=== How many disagreeing replies each cell is based on ===")
print(counts.to_string())


# 2. Which differences are "clear" (95% range does not include zero)?
def clear(df):
    return df[(df["ci_low"] > 0) | (df["ci_high"] < 0)]


e = pd.read_csv("results/election_vs_spring.csv")
print(f"\n=== Clear election-vs-April differences ({len(clear(e))} of {len(e)} comparisons) ===")
print(
    clear(e)[
        [
            "community",
            "year",
            "measure",
            "subset",
            "election_share",
            "spring_share",
            "difference",
            "ci_low",
            "ci_high",
        ]
    ]
    .round(2)
    .to_string(index=False)
)

c = pd.read_csv("results/change_since_2012.csv")
print(f"\n=== Clear changes since 2012 ({len(clear(c))} of {len(c)} comparisons) ===")
print(
    clear(c)[["community", "year", "measure", "subset", "difference", "ci_low", "ci_high"]]
    .round(2)
    .to_string(index=False)
)
