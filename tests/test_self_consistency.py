import pytest

from calidist.evaluation import self_consistency


def test_consistency_is_majority_share():
    label, share = self_consistency.consistency_confidence(["a", "b", "a", "a"])
    assert label == "a"
    assert share == 0.75


def test_entropy_is_one_when_all_agree():
    assert self_consistency.entropy_confidence(["c", "c", "c"]) == 1.0


def test_entropy_is_zero_for_even_split():
    assert self_consistency.entropy_confidence(["a", "b"]) == pytest.approx(0.0)


def test_fsd_is_top_minus_second_share():
    assert self_consistency.fsd_confidence(["a", "a", "a", "b", "c"]) == pytest.approx(0.6 - 0.2)
