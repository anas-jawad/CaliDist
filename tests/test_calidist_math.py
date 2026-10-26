"""Hand-worked checks of the CaliDist formulas (paper Eq. 1-6)."""
import numpy as np
import pytest

from calidist.evaluation import calidist


def test_mu_counts_only_changed_answers():
    # 4 distracted answers; two changed from "a", with confidences 0.6 and 0.2
    mu = calidist.get_mu("a", ["a", "b", "c", "a"], [0.9, 0.6, 0.2, 0.8])
    assert mu == pytest.approx((0.6 + 0.2) / 4)


def test_mu_is_zero_when_nothing_changes():
    assert calidist.get_mu("b", ["b", "b"], [0.7, 0.9]) == 0.0


def test_mu_needs_at_least_one_answer():
    with pytest.raises(ValueError):
        calidist.get_mu("a", [], [])


def test_delta_is_distance_from_mean_distracted_confidence():
    assert calidist.get_delta(0.9, [0.5, 0.7]) == pytest.approx(0.3)


def test_raw_lambda_uses_paper_epsilon():
    assert calidist.EPSILON == 1e-10
    assert calidist.get_raw_lambda(0.2, 0.4) == pytest.approx(0.8 / (0.4 + 1e-10))


def test_normalization_uses_dev_bounds_and_does_not_clip():
    lambda_min, lambda_max = calidist.get_lambda_bounds([1.0, 3.0, 5.0])
    assert (lambda_min, lambda_max) == (1.0, 5.0)
    normalized = calidist.normalize_lambdas([1.0, 3.0, 5.0, 7.0], lambda_min, lambda_max)
    assert normalized == pytest.approx([0.0, 5.0, 10.0, 15.0])


def test_sigmoid_is_one_half_at_alpha():
    assert calidist.sigmoid(np.array([2.5]), 2.5, 3.0)[0] == pytest.approx(0.5)


def test_sigmoid_follows_paper_sign():
    # 1 / (1 + exp(-beta * (lambda - alpha))) with lambda=4, alpha=1, beta=0.5
    expected = 1.0 / (1.0 + np.exp(-0.5 * (4 - 1)))
    assert calidist.sigmoid(np.array([4.0]), 1.0, 0.5)[0] == pytest.approx(expected)


def test_calibrate_scales_original_confidence():
    calibrated = calidist.calibrate([0.8], [2.0], 2.0, 1.0)
    assert calibrated[0] == pytest.approx(0.4)


def test_alpha_beta_search_lowers_brier():
    rng = np.random.default_rng(0)
    lambdas = rng.uniform(0, 10, 200)
    # Samples with a high lambda are usually right, low lambda usually wrong
    is_correct = (rng.uniform(0, 10, 200) < lambdas).astype(float)
    original_confs = np.full(200, 0.95)

    alpha, beta, best_brier = calidist.find_alpha_beta(lambdas, original_confs, is_correct)

    brier_before = np.mean((original_confs - is_correct) ** 2)
    assert best_brier < brier_before
    assert alpha in calidist.ALPHA_CANDIDATES
    assert beta in calidist.BETA_CANDIDATES
