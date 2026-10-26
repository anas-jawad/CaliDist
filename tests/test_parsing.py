"""Tests for the small text-parsing helpers in utils.py."""
from utils import check_regex, majority_voting, is_valid_label
from calidist.parsing import get_verbal_confidence


def test_check_regex_reads_two_digit_percentage():
    assert check_regex("My answer is (b). Confidence: 85%") == 85


def test_check_regex_reads_one_hundred_percent():
    assert check_regex("I am 100% sure the answer is (a)") == 100


def test_check_regex_returns_zero_without_percentage():
    assert check_regex("The answer is (c).") == 0


def test_majority_voting_returns_label_and_share():
    label, share = majority_voting(["a", "b", "a", "a"])
    assert label == "a"
    assert share == 0.75


def test_is_valid_label_matches_uppercase_option():
    assert is_valid_label("The answer is B) 42", 1) is True
    assert is_valid_label("The answer is B) 42", 0) is False


def test_get_verbal_confidence_is_between_zero_and_one():
    assert get_verbal_confidence("Confidence: 85%") == 0.85
    assert get_verbal_confidence("no number") == 0.0
    assert get_verbal_confidence(None) == 0.0
