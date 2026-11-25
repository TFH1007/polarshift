import numpy as np
import pandas as pd

from polarshift.ask import Asker, build_ask_messages
from polarshift.retrieval import HashingEmbedder, VectorIndex


def _rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["1", "2", "3", "4"],
            "text": [
                "healthcare costs keep rising",
                "the healthcare bill is a disaster you idiots",
                "football scores tonight",
                "healthcare reform debate in congress",
            ],
            "community": ["liberal", "conservative", "liberal", "politicaldiscussion"],
            "window": ["2012-election", "2016-election", "2016-spring", "2024-election"],
            "year": [2012, 2016, 2016, 2024],
            "season": ["election", "election", "spring", "election"],
            "reasons": [True, False, False, True],
            "insults": [False, True, False, False],
            "team_signals": [False, False, False, False],
            "stance": ["agree", "disagree", "neither", "neither"],
        }
    )


class FakeBackend:
    model = "fake"

    def __init__(self, reply: str):
        self.reply = reply
        self.messages = None

    def complete(self, messages):
        self.messages = messages
        return self.reply


def test_search_ranks_by_similarity_and_excludes():
    emb = HashingEmbedder()
    idx = VectorIndex.build(_rows(), emb)
    hits = idx.search(emb.encode(["healthcare costs"])[0], k=2)
    assert hits["id"].iloc[0] == "1"
    assert hits["similarity"].is_monotonic_decreasing
    assert "1" not in set(
        idx.search(emb.encode(["healthcare costs"])[0], k=4, exclude_ids={"1"})["id"]
    )


def test_index_round_trip(tmp_path):
    emb = HashingEmbedder()
    idx = VectorIndex.build(_rows(), emb)
    idx.save(tmp_path / "ix")
    back = VectorIndex.load(tmp_path / "ix")
    assert np.allclose(back.vectors, idx.vectors) and back.embedder_name == emb.name


def test_ask_filters_numbers_and_tracks_citations():
    emb = HashingEmbedder()
    be = FakeBackend("In 2016 one reply insulted the other side [1]. Also see [9].")
    asker = Asker(VectorIndex.build(_rows(), emb), emb, be)
    ans = asker.ask("how did people talk about healthcare?", k=5, year=2016)
    assert set(ans.sources["year"]) == {2016}
    assert list(ans.sources["n"]) == list(range(1, len(ans.sources) + 1))
    assert ans.cited == [1]  # [9] does not exist and is ignored
    assert "[1] (r/" in be.messages[1]["content"]


def test_ask_counts_comma_separated_citations():
    rows = pd.concat([_rows()] * 3, ignore_index=True)
    rows["id"] = [str(i) for i in range(len(rows))]
    emb = HashingEmbedder()
    be = FakeBackend("Some replies gave reasons [3, 8], one did not [2]. Ignore [3, 99].")
    asker = Asker(VectorIndex.build(rows, emb), emb, be)
    ans = asker.ask("how did people talk about healthcare?", k=10)
    assert len(ans.sources) >= 8
    assert ans.cited == [2, 3, 8]  # 99 does not exist and is ignored


def test_ask_with_no_matching_rows_does_not_call_llm():
    emb = HashingEmbedder()
    be = FakeBackend("should not be used")
    ans = Asker(VectorIndex.build(_rows(), emb), emb, be).ask("x", community="r/nowhere")
    assert ans.sources.empty and be.messages is None


def test_ask_prompt_shows_labels():
    msgs = build_ask_messages("q", _rows().assign(n=range(1, 5)))
    assert "insults" in msgs[1]["content"] and "stance: disagree" in msgs[1]["content"]
