# PolarShift

**A pilot study of how discourse takes place in US political subreddits, 2012–2024, measured with a local LLM, RAG, and human-validated labels.**

Finding Summary: Political Reddit didn't get more hostile; it got briefer. Long, reasoned replies roughly halved as a share of replies in r/Conservative and r/politics between 2012 and 2024, agreement shifted from reasoned to bare, and insult rates stayed flat.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig1_length_dark.png">
  <img src="results/figures/fig1_length.png" alt="Left: median reply length fell in all three subreddits from 2012 to 2024. Right: the raw share of replies giving reasons fell from 43% to 32%, the length-adjusted share stayed near 37%, and the insult share stayed near 21%.">
</picture>

*Left: median reply length by subreddit (95% bootstrap interval). Right: share of replies giving reasons (raw and adjusted to a fixed length mix) and share containing insults, with 95% Wilson intervals. Each year pools an April week and the election week. Labels come from a local LLM with retrieval (Qwen 2.5 7B), checked against 150 hand-labeled gold replies (stance κ = 0.44). n = 2,304 labeled replies across 24 subreddit-weeks.*

---

## How this started

This research premise came from a simple observation. I noticed that nowadays a lot of political content seemed to come off as either vitriolic or simply echo-chambering, from all sides. Most content didn't try to convince anyone through discussion; it villainized the other side and amplified its own, a pattern I saw throughout most of social media. That raised a question: is this a trend that has become more pronounced in recent years, or merely a coincidence of what my algorithm is feeding me?

For that, I set out to test the hypothesis that political discourse online has shifted from persuasion toward identity signaling and insult. For a manageable scope, I focused on my own regional politics, the US political scene. I chose Reddit because its archives are available for non-commercial research, and its threaded replies show exactly who is responding to whom. Thus, the initial hypothesis was:

> In US political subreddits from 2012 to 2024, replies shifted away from persuasion toward insult and team signaling, and agreement increasingly took the form of attacking the other side.

Furthermore, I wanted to test:
- **H1, persuasion:** the share of replies containing a persuasion attempt declined.
- **H2, insult:** the share of replies containing insults rose.
- **H3, team signaling/echo-chambering:** the share of replies signaling team loyalty rose.
- **H4, agreement style:** among agreeing replies, the share that attack the other side rose.
- **Election periods (exploratory):** do these measures spike during election seasons compared with the surrounding months? All four elections are tested the same way; this is a pattern check, not a causal claim.

---

## Evolution of the hypothesis

The final study looks quite different from my original idea. Each change came from running into a real problem.

### 1. From one score to separate measures

My first design was giving every comment a single score: simply identity signaling minus persuasion. The appeal was simplicity. One number per comment, averaged per subreddit per year, would give a single trend line: if it climbed over time, discussion was tipping from persuasion toward identity. When I looked at what that number would actually do, though, it didn't work. A reply like "lol" and a reply that makes a good argument *and* insults someone would both score zero, for completely different reasons. If insults and persuasion both rose, the score would stay flat and hide both changes. So I dropped the single score. Every result is now a share of replies, and each part of the hypothesis is tested on its own.

### 2. Adding agreement and disagreement

While going through discussion threads and comments, I realized that only checking whether people insult each other was limiting. Since I was always interested in *how* people respond to each other, I decided to mark every reply as agreeing, disagreeing, or neither toward the comment it answers. This gave the study more clarity and its two headline questions:

1. **When people disagree, do they give reasons or insult?**
2. **When people agree, do they reason, cheer, show warmth, or attack the other side?**

The second question matters most in one-sided communities (the echo chambers), where people mostly agree with each other but the *way* they agree might have changed.

### 3. From three-month seasons to one-week windows

Three months of r/politics during an election year is hundreds of thousands to millions of comments. So I switched to **one-week windows** around the most intense moments:

- **Election week:** Saturday to Friday, with Election Day (Tuesday) in the middle.
- **April week:** a non-election comparison week in the same year, starting April 14.

For each of 2012, 2016, 2020, and 2024. This is mainly to keep the pilot at a viable scope.

### 4. The codebook went through four versions

The codebook is the rulebook that defines each label, for me and for the AI. It changed the most:

- **v1:** 8 labels in two families, persuasion vs identity.
- **v2:** three families (persuasion, insult, team signaling) plus stance.
- **v2.1:** I added `personal_insult` to cover insults aimed at one person. I also tightened the hedging and evidence rules, added a sarcasm rule, and made every example side-neutral, because one-sided examples could teach the AI that hostility "looks like" one side.
- **v3:** after reading 200 real replies, I simplified to **7 labels in 4 families**. Three things in the real data drove this. Sarcasm mocking *ideas* was everywhere and had no label. Some labels, like dehumanization, were too rare to measure. Questions tended to fall into three kinds: genuine, condescending, and arguments phrased as questions. I also renamed "persuasion" to **reasoning**, because whether someone *offers reasons* is observable; whether they intend to persuade isn't.

The final labels:

| Family | Label | Covers |
|---|---|---|
| Reasoning | `gives_reason` | A reason, fact, source, correction, counter-example, or a question that makes a real point |
| | `qualified_claim` | Hedges and concessions ("I think", "yes, but") |
| | `genuine_question` | Sincerely asks for information or reasoning |
| Insult | `personal_insult` | Insults a specific person: the other commenter or a named figure |
| | `contempt` | Mocks a group, idea, or policy: sarcasm, condescending questions, dehumanizing language |
| Team | `ingroup_signaling` | Cheering or loyalty for one's own side |
| Goodwill | `goodwill` | Warmth, thanks, or respect |

Plus **stance** (agree / disagree / neither) and **is_political**. Swearing alone isn't an insult, and neutral jokes get no label. With the renaming, H1 became: *the share of replies that give reasons declined.*

---

## Data

### Communities

I chose **r/politics** (large, left-leaning), **r/Conservative** (right-leaning), and **r/PoliticalDiscussion** (a discussion forum with strict civility rules). I considered r/Liberal (too small) and r/news (much of it isn't political). r/PoliticalDiscussion's rules mean it measures partly what moderators allow, which I treat as a feature for comparison rather than a flaw.

| | |
|---|---|
| Source | Arctic Shift Reddit archive |
| Communities | r/politics, r/Conservative, r/PoliticalDiscussion |
| Windows | April week and election week of 2012, 2016, 2020, 2024 (8 windows, 24 community-windows) |
| Raw comments | from 1,755 (r/Conservative, April 2012) to 957,200 (r/politics, November 2020) per window |
| Unit | replies only, each with the comment it answers |
| Sample | 13,263 replies (504–588 per community-window) |

### Data cleaning

I kept only replies, and dropped deleted comments, bots, comments under five words, and replies whose parent comment was missing or deleted, since stance can't be judged without the parent. Each window was sampled at random with a fixed seed, so the sample is reproducible.

---

## Method

1. **Hand labels.** I labeled **150 replies** myself, blind to subreddit and year, so neither could sway my judgement. They were split at random into **75 examples** the AI may see and **75 test replies** it is graded on but never shown. All gold labels are mine alone.
2. **AI labeler.** `qwen2.5:7b`, running locally through Ollama at temperature 0. Every answer is checked against the codebook's format; malformed answers are retried, and failures are recorded rather than dropped. Every answer is cached.
3. **RAG (retrieval-augmented labeling).** For each reply, the 4 most similar of my hand-labeled examples (found with `bge-small-en-v1.5` embeddings) are shown to the AI as worked examples before it labels the reply.
4. **Evaluation.** Plain vs RAG on the 75 test replies, per label, per family, and for stance. Agreement is measured with **Cohen's kappa** (Cohen, 1960). Plain percent agreement is misleading when a label is rare: if only 5% of replies contain an insult, an AI that always says "no" is 95% "correct". Kappa corrects for the agreement you'd expect by chance, so 0 means no better than chance and 1 means perfect agreement. The 95% ranges come from bootstrapping (Efron, 1979): resampling the 75 test replies with replacement 2,000 times and recomputing kappa each time.
5. **Main run.** 2,400 replies (100 per community-window, none from my hand-labeled set), labeled with RAG. All 2,400 answers were valid; 2,304 were political and form the results.
6. **Analysis.** Each result is a share of replies with a **95% Wilson interval** (Wilson, 1927), a way of putting error bars on a percentage that stays accurate with small samples and with shares near 0% or 100%, where the textbook formula breaks down. Differences between two shares (election week vs April of the same year; each year vs 2012) use Newcombe's method (Newcombe, 1998), which builds on Wilson intervals. A difference counts as "clear" when its interval doesn't include zero. I also checked reply length.

---

## How reliable is the AI labeler?

On the 75 test replies, compared with my labels (kappa: 0 = chance, 1 = perfect agreement):

| Measure | Plain | RAG |
|---|---|---|
| **Stance** | 57% correct, κ 0.23 (0.06–0.40) | **67% correct, κ 0.44 (0.26–0.61)** |
| **Gives reasons** (any reasoning label) | **κ 0.60 (0.41–0.76)** | κ 0.43 (0.23–0.61) |
| **Insults** (personal or contempt) | κ 0.45 (0.23–0.66) | κ 0.47 (0.23–0.67) |
| qualified_claim | κ 0.14 | κ −0.03 |
| genuine_question, ingroup_signaling, goodwill | 1–3 examples each: too few to evaluate | |

How often each one said "yes", compared with me:

| | Me | Plain | RAG |
|---|---|---|---|
| Gives reasons | 55% | 48% | 36% |
| Insults | 33% | 31% | 20% |

RAG clearly improved stance, matched plain on insults, and was worse on reasons. It also made the AI more cautious, so it under-reports both reasons and insults. I chose RAG for the main run, decided by the overall comparison rather than label by label, for two reasons: stance is the foundation of both headline questions, and the main findings are comparisons over time, which are less affected by a consistent under-count than absolute levels are.

---

## Findings

### 1. Insults did not rise (H2 not supported)

Insult shares stayed roughly flat, at about 13–46% of disagreeing replies, with no upward trend in any community. The only clear change since 2012 was a *drop* (r/PoliticalDiscussion, 2016, −7 points).

Earlier research is mixed here. A large study of eight platforms over 34 years found that conversation patterns, including toxicity, stayed remarkably consistent across platforms and over time (Avalle et al., 2024), which fits my result. But a study focused on political subreddits found offensive comments rose sharply from 2015 to 2017, mostly in right-leaning communities (Nithyanand, Schaffner & Gill, 2017), which doesn't. Their study tracked continuous monthly data and used a different measure of offensiveness, while mine looks at one-week snapshots four years apart, so the two aren't directly comparable. That makes it worth a bigger follow-up.

### 2. Reason-giving declined in two of three communities (H1 partly supported)

Change in the share of all replies giving reasons, compared with 2012:

| | 2016 | 2020 | 2024 |
|---|---|---|---|
| r/Conservative | **−11 points** | **−13 points** | **−16 points** |
| r/politics | | | **−13 points** |
| r/PoliticalDiscussion | no clear change | no clear change | no clear change |

r/Conservative's decline is clear in all three later years and grows steadily. It's tempting to read this as a shift in the community's culture, but this data can't say why; it could just as well be a change in who is posting.

### 3. Agreement shifted from reasoned to bare

Among agreeing replies:

| | Reasoned agreement, 2012 → 2016 → 2020 → 2024 | Bare agreement, 2012 → 2016 → 2020 → 2024 |
|---|---|---|
| r/Conservative | 63% → 40% → 33% → 21% | 29% → 43% → 45% → 61% |
| r/politics | 56% → 56% → 39% → 32% | 32% → 34% → 50% → 49% |
| r/PoliticalDiscussion | 58% → 62% → 53% → 56% | 28% → 38% → 45% → 38% |

People increasingly agree without saying why ("Exactly." instead of "Exactly, because…"). Agreement that attacks the other side rose in r/Conservative from 3% to 11–12%, the direction H4 predicted, but that is only a handful of replies, so I treat it as **suggestive, not established**.

### 4. It is mostly about length

Replies got much shorter:

| | Median length, 2012 → 2024 | Share of long replies (36+ words), 2012 → 2024 | Long replies giving reasons, 2012 → 2024 |
|---|---|---|---|
| r/Conservative | 34 → 16 words | 48% → 22% | 58% → 61% |
| r/politics | 30 → 16 words | 43% → 20% | 56% → 45% |
| r/PoliticalDiscussion | 38 → 28 words | 53% → 40% | 67% → 72% |

When people wrote at length, they gave reasons about as often as in 2012 (r/politics' drop among long replies rests on few replies and is uncertain). The decline in reasoning comes mostly from **fewer long, developed replies**. To check this directly, I binned replies by length (under 20, 20–50, 51–100, over 100 words), took the reason-giving rate within each bin, and reweighted every year to the same pooled length mix (direct standardization). Pooled across subreddits, the raw share giving reasons fell from 43% to 32% between 2012 and 2024; adjusted for length it went from 38% to 36%, a change well inside the intervals. So the drop is mostly length, not entirely: the adjusted line still slips slightly. r/PoliticalDiscussion also got shorter but stayed just as reasoned, so length isn't the whole story.

I'm curious whether this connects to broader changes, like shorter attention spans or more people commenting from their phones. This data can't test that, though, and since long replies were just as reasoned as before, it looks more like people writing less than people reasoning worse.

### 5. Election weeks had fewer reasons than April (exploratory)

Four of the six clear election-vs-April differences were about reasons, all in the same direction: fewer reasons in election week (−18 to −24 points). Election weeks had fewer reasons in 8 of 12 community-years. But election-week threads are often live result tracking rather than debate, so this may reflect a different kind of conversation rather than worse reasoning.

### 6. r/PoliticalDiscussion is consistently more reasoned

Among disagreeing replies, r/PoliticalDiscussion had 42–59% giving reasons and 13–30% insulting in every year, more reasoned and less insulting than the other two. That fits its civility rules, and it is a useful sign the measurement behaves sensibly.

### A note on chance

The analysis made many comparisons. With 95% intervals, about 1 in 20 looks "clear" by luck alone: 6 of 72 election comparisons and 7 of 54 year comparisons were clear, against roughly 3–4 and 3 expected by chance. So I rely on the **consistent patterns** (Findings 2–4), not on isolated results.

### What happened to each hypothesis

| | Result |
|---|---|
| H1, reasoning declined | **Partly supported:** r/Conservative and r/politics, mostly via shorter replies |
| H2, insults rose | **Not supported:** flat |
| H3, team signaling rose | **Untestable:** too rare to measure reliably at this scale |
| H4, agreement by attack rose | **Suggestive only:** right direction in r/Conservative, too few replies |
| Election periods | **Fewer reasons in election weeks**, likely partly due to live-thread format |

---

## Conclusion

This project showed that it's possible to analyze a lot of this data and pick up real patterns, even though most of my hypotheses weren't supported yet. A dataset and scope this size, using only Reddit, isn't enough to prove the point one way or another; a longer timeline and more subreddits could help identify the patterns more clearly. The goal of this pilot wasn't to settle the question, but to see whether I could build a working mechanism to study it further. The limitations are listed below.

## Limitations

**Measurement**
- **One annotator.** All gold labels are mine, so there is no human–human agreement to compare the AI against.
- **The AI under-detects** reasons (36% vs my 55%) and insults (20% vs 33%), so absolute levels are underestimates. Comparisons over time assume this bias is similar across years.
- `qualified_claim` is unreliable, and `genuine_question`, `ingroup_signaling` and `goodwill` couldn't be evaluated.
- **Codebook choices shape results.** Contempt includes mocking ideas, and agreement styles use a fixed priority order (attacking > reasoned > cheering > warm > bare).
- **The AI sees the parent comment but not the post,** so some context is missing.

**Scope, sample and design**
- **Pilot scope.** I originally planned to include echo chambers, conversation-level responsiveness, and monthly data across twelve years. That was too much for one person on a personal device (an M3 MacBook Pro with 18 GB of memory), so I kept what could be measured reliably from individual replies.
- **Pilot size:** about 30–60 agreeing or disagreeing replies per community-window, so error bars are wide.
- **Window coverage varies slightly:** most files cover Saturday–Thursday, and a few large r/politics files cover fewer days. Times are in UTC.
- **Replies to older comments are missing:** a reply was kept only if its parent comment was in the same week's file.
- **Many comparisons:** some "clear" differences are likely chance.
- **Three communities only.** r/politics leans left, and r/PoliticalDiscussion's rules shape its tone.
- **April 2020** fell during the first COVID lockdowns.
- **Election-week threads** are partly live commentary.

**Interpretation**
- **Not causal.** The data shows when things differ, not why.
- **Reddit's users changed** over twelve years, so shifts may reflect new people rather than the same people changing.
- **Why replies got shorter** (mobile use, platform design, culture) is outside this data.
- **Deleted and removed comments are missing,** and moderation changed over time.
- **Echo chambers were not measured,** although they were part of my original motivation.

**Data and ethics**
- Reddit's terms on bulk data are restrictive, and this is a non-commercial research pilot.
- Only aggregate results and short quotes are shared. No usernames and no raw data are published; the `data/` folder is excluded from version control.

---

## Future work

- **A fresh test set** to improve the prompt without tuning on the existing one.
- **A second annotator** to measure human–human agreement.
- **Post titles as context,** more communities, and more years.
- **Separating attacks on people from attacks on ideas.**
- **Comparing models** (for example, a 14B model).
- **Distillation:** training a small model on the AI's labels to score all 13,263 replies.
- **Echo chambers:** who replies to whom, and how often anyone disagrees.

---

## Reproduce

```bash
make install-all
export POLARSHIFT_LLM_URL=http://localhost:11434/v1
export POLARSHIFT_LLM_MODEL=qwen2.5:7b

polarshift ingest data/raw/*.jsonl
polarshift gold-export data/replies.parquet              # sheet for hand labeling
polarshift gold-import data/gold/labeled_150.csv
polarshift embed data/gold/pool.parquet --out data/index/pool
polarshift annotate data/gold/test.parquet --out data/eval/zero.parquet
polarshift annotate data/gold/test.parquet --out data/eval/rag.parquet --rag-pool data/index/pool
polarshift agree data/gold/test.parquet data/eval/zero.parquet data/eval/rag.parquet --names zero-shot rag
polarshift sample data/replies.parquet --exclude data/gold/gold.parquet
polarshift annotate data/to_annotate.parquet --out data/annotated.parquet --rag-pool data/index/pool
polarshift score data/annotated.parquet --out data/scored.parquet
polarshift analyze data/scored.parquet --out-dir results
python scripts/figure_length.py                          # Figure 1 (pip install -e ".[figures]")
```

---

## References

- Avalle, M., Di Marco, N., Etta, G., et al. (2024). Persistent interaction patterns across social media platforms and over time. *Nature*, 628, 582–589. https://doi.org/10.1038/s41586-024-07229-y
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.
- Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics*, 7(1), 1–26.
- Newcombe, R. G. (1998). Interval estimation for the difference between independent proportions: Comparison of eleven methods. *Statistics in Medicine*, 17(8), 873–890.
- Nithyanand, R., Schaffner, B., & Gill, P. (2017). Online political discourse in the Trump era. arXiv:1711.05303. https://arxiv.org/abs/1711.05303
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212.

---

## A note on tools

I used AI coding assistants to help build and refactor parts of the codebase. The research question, the code skeleton, the scope decisions, the codebook, and all 150 hand labels are my own.
