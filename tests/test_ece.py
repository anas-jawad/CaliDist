"""The ECE used during alpha/beta search must match the notebook's get_ece."""
import numpy as np

from alpha_beta_finder import _ECELoss


def notebook_get_ece(pred_confs, is_correct, num_bins=10):
    """Copied from recalc_results.ipynb."""
    bins = np.linspace(0, 1, num_bins + 1)
    bin_indices = np.digitize(pred_confs, bins) - 1
    ece = 0.0
    for i in range(num_bins):
        bin_mask = (bin_indices == i)
        if np.sum(bin_mask) > 0:
            bin_confidence = np.mean(pred_confs[bin_mask])
            bin_accuracy = np.mean(is_correct[bin_mask])
            ece += np.abs(bin_confidence - bin_accuracy) * np.sum(bin_mask) / len(pred_confs)
    return ece


def test_ece_matches_notebook():
    confidences = np.array([0.95, 0.85, 0.72, 0.55, 0.33, 0.91, 0.66])
    predictions = ["a", "b", "a", "c", "b", "a", "c"]
    gold_labels = ["a", "a", "a", "c", "c", "a", "b"]

    is_correct = []
    for i in range(len(predictions)):
        if predictions[i] == gold_labels[i]:
            is_correct.append(1.0)
        else:
            is_correct.append(0.0)
    is_correct = np.array(is_correct)

    ece, accuracy = _ECELoss(n_bins=10).forward(confidences, predictions, gold_labels)

    assert abs(ece - notebook_get_ece(confidences, is_correct)) < 1e-12
    assert abs(accuracy - np.mean(is_correct)) < 1e-12


def test_ece_is_zero_when_confidence_equals_accuracy():
    confidences = np.array([1.0, 1.0, 1.0])
    ece, accuracy = _ECELoss(n_bins=10).forward(confidences, ["a", "b", "c"], ["a", "b", "c"])
    assert ece == 0.0
    assert accuracy == 1.0
