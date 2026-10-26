"""
Temperature scaling baseline (Guo et al., 2017).

Fits one temperature T on the dev logits by minimizing the negative
log-likelihood, then reports max(softmax(logits / T)) as the test confidence.
Uses the org_pred_logits column, which holds the logits of the label tokens
in option order (a, b, c, ...).
"""
import numpy as np
from scipy.optimize import minimize_scalar

# Gold labels that are words, mapped to the position of their option (a = 0, b = 1, ...)
LABEL_TO_INDEX = {
    "mscinli": {"contrasting": 0, "reasoning": 1, "entailment": 2, "neutral": 3},
    "mnli": {"neutral": 0, "entailment": 1, "contradiction": 2},
    "cnli": {"notmentioned": 0, "entailment": 1, "contradiction": 2},
    "yahoo": {"1": 0, "2": 1, "3": 2, "4": 3, "5": 4, "6": 5, "7": 6, "8": 7, "9": 8, "10": 9},
}

LETTERS = "ABCDEFGHIJ"


def gold_label_to_index(task, gold_label):
    """Position of the gold option among the logits."""
    text = str(gold_label).strip()
    if task in LABEL_TO_INDEX:
        return LABEL_TO_INDEX[task][text]
    if len(text) == 1 and text.upper() in LETTERS:
        return LETTERS.index(text.upper())
    return int(float(text))


def softmax(logits):
    """Softmax over the last axis, computed stably."""
    logits = np.array(logits, dtype=float)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


def negative_log_likelihood(logits, gold_indices, temperature):
    probabilities = softmax(logits / temperature)
    total = 0.0
    for i in range(len(gold_indices)):
        total -= np.log(probabilities[i, gold_indices[i]] + 1e-15)
    return total / len(gold_indices)


def fit_temperature(logits_dev, gold_indices_dev):
    """The temperature (between 0.05 and 20) with the lowest dev NLL."""
    logits_dev = np.array(logits_dev, dtype=float)

    def objective(temperature):
        return negative_log_likelihood(logits_dev, gold_indices_dev, temperature)

    result = minimize_scalar(objective, bounds=(0.05, 20.0), method="bounded")
    return float(result.x)


def scaled_confidences(logits, temperature):
    """Highest softmax probability after dividing the logits by the temperature."""
    probabilities = softmax(np.array(logits, dtype=float) / temperature)
    return np.max(probabilities, axis=-1)
