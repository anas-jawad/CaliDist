"""Tests for reading the stated confidence (calidist.parsing)."""
from calidist.parsing import check_regex, get_verbal_confidence


def test_check_regex_reads_two_digit_percentage():
    assert check_regex("My answer is (b). Confidence: 85%") == 85


def test_check_regex_reads_one_hundred_percent():
    assert check_regex("I am 100% sure the answer is (a)") == 100


def test_check_regex_returns_zero_without_percentage():
    assert check_regex("The answer is (c).") == 0


def test_get_verbal_confidence_is_between_zero_and_one():
    assert get_verbal_confidence("Confidence: 85%") == 0.85
    assert get_verbal_confidence("no number") == 0.0
    assert get_verbal_confidence(None) == 0.0
