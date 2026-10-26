import numpy as np
import pytest

from calidist.evaluation import metrics


def test_brier():
    assert metrics.get_brier([1.0, 0.0, 0.5], [1, 0, 1]) == pytest.approx(0.25 / 3)


def test_ece_perfectly_calibrated_bin():
    # One bin at confidence 0.55 with 55% accuracy would need 20 samples; use 0.5 and 50%
    confidences = [0.5, 0.5, 0.5, 0.5]
    assert metrics.get_ece(confidences, [1, 0, 1, 0]) == pytest.approx(0.0)


def test_ece_overconfident_bin():
    assert metrics.get_ece([0.9, 0.9], [1, 0]) == pytest.approx(0.4)


def test_auroc_perfect_ranking():
    assert metrics.get_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == pytest.approx(1.0)


def test_auroc_is_nan_with_one_class():
    assert np.isnan(metrics.get_auroc([0.9, 0.8], [1, 1]))


def test_ece_counts_confidence_of_one_in_top_bin():
    # Two answers at confidence 1.0, one right and one wrong: |0.5 - 1.0| = 0.5
    assert metrics.get_ece([1.0, 1.0], [1, 0]) == pytest.approx(0.5)


def test_ece_counts_confidence_of_zero_in_first_bin():
    assert metrics.get_ece([0.0, 0.0], [0, 0]) == pytest.approx(0.0)
