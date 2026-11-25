import pandas as pd
import pytest

from polarshift.codebook import LABEL_KEYS
from polarshift.gold import _is_yes, export_csv, import_csv, sample_for_labeling, split_pool_test
from polarshift.synthetic import make_replies


@pytest.fixture
def replies():
    return make_replies(per_cell=20, seed=3)


def test_sample_covers_every_cell(replies):
    s = sample_for_labeling(replies, n=48)
    assert len(s) == 48
    assert s.groupby(["community", "window"]).ngroups == 24


def test_export_hides_metadata_and_import_validates(tmp_path, replies):
    sample = sample_for_labeling(replies, n=4)
    path = tmp_path / "to_label.csv"
    export_csv(sample, path)
    sheet = pd.read_csv(path)
    assert "window" not in sheet and "community" not in sheet  # blind labeling

    sheet["is_political"] = 1
    for k in LABEL_KEYS:
        sheet[k] = 0
    sheet.loc[0, "gives_reason"] = 1
    sheet["stance"] = ["agree", "disagree", "neither", ""]  # blank stance -> neither
    sheet.to_csv(path, index=False)
    gold = import_csv(path, replies)
    assert len(gold) == 4 and gold["gives_reason"].sum() == 1
    assert set(gold["stance"]) == {"agree", "disagree", "neither"}
    assert "window" in gold  # metadata joined back after labeling

    sheet.loc[1, "stance"] = "maybe"
    sheet.to_csv(path, index=False)
    with pytest.raises(ValueError, match="row 3"):
        import_csv(path, replies)


def test_pool_and_test_never_overlap(replies):
    pool, test = split_pool_test(replies.head(300))
    assert len(pool) == len(test) == 150
    assert not set(pool["id"]) & set(test["id"])


def test_is_yes_reads_spreadsheet_cells():
    assert _is_yes("1.0", default=False) is True
    assert _is_yes("0.0", default=True) is False
    assert _is_yes("", default=True) is True
    assert _is_yes("", default=False) is False
    with pytest.raises(ValueError):
        _is_yes("2", default=False)
