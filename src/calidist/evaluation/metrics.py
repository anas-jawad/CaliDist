"""Calibration metrics: ECE, Brier score and AUROC (paper Appendix H)."""
import numpy as np
from sklearn.metrics import roc_auc_score


def get_ece(confidences, is_correct, num_bins=10):
    """
    Expected Calibration Error (Guo et al., 2017) with equal-width bins.
    Bin i covers (i/num_bins, (i+1)/num_bins]; the first bin also includes 0,
    so every confidence in [0, 1], including exactly 1.0, falls in one bin.
    """
    confidences = np.array(confidences, dtype=float)
    is_correct = np.array(is_correct, dtype=float)
    bin_edges = np.linspace(0, 1, num_bins + 1)

    ece = 0.0
    for i in range(num_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]
        if i == 0:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences > lower) & (confidences <= upper)
        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_confidence = np.mean(confidences[in_bin])
            bin_accuracy = np.mean(is_correct[in_bin])
            ece += np.abs(bin_confidence - bin_accuracy) * bin_size / len(confidences)
    return float(ece)


def get_brier(confidences, is_correct):
    """Brier score: mean squared difference between confidence and correctness."""
    confidences = np.array(confidences, dtype=float)
    is_correct = np.array(is_correct, dtype=float)
    return float(np.mean((confidences - is_correct) ** 2))


def get_auroc(confidences, is_correct):
    """AUROC of confidence for telling correct from incorrect answers. NaN if only one class is present."""
    is_correct = np.array(is_correct, dtype=int)
    if len(np.unique(is_correct)) < 2:
        return float("nan")
    return float(roc_auc_score(is_correct, np.array(confidences, dtype=float)))


def get_all_metrics(confidences, is_correct):
    """ECE, Brier and AUROC in one dictionary."""
    return {
        "ece": get_ece(confidences, is_correct),
        "brier": get_brier(confidences, is_correct),
        "auroc": get_auroc(confidences, is_correct),
    }
