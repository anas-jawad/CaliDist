"""
Self-consistency baselines (paper Section 4): Consistency, Entropy and FSD.
Each sample has N sampled answers (15 in the paper); the prediction is the
majority answer and the confidence comes from how much the answers agree.
"""
import numpy as np


def count_answers(labels):
    """Each distinct answer with its share of the votes, most common first."""
    counts = {}
    order = []
    for label in labels:
        key = str(label)
        if key not in counts:
            counts[key] = 0
            order.append(key)
        counts[key] += 1

    shares = []
    for key in order:
        shares.append((key, counts[key] / len(labels)))
    # Most votes first; ties keep the order in which answers first appeared
    shares.sort(key=lambda item: item[1], reverse=True)
    return shares


def consistency_confidence(labels):
    """Majority answer and its share of the votes (Wang et al., 2023)."""
    shares = count_answers(labels)
    majority_label, majority_share = shares[0]
    return majority_label, majority_share


def entropy_confidence(labels):
    """1 - normalized Shannon entropy of the answer distribution."""
    shares = count_answers(labels)
    if len(shares) <= 1:
        return 1.0
    entropy = 0.0
    for label, share in shares:
        entropy -= share * np.log2(share)
    max_entropy = np.log2(len(shares))
    return float(1 - entropy / max_entropy)


def fsd_confidence(labels):
    """First-Second-Distance: share of the top answer minus share of the runner-up (Lyu et al., 2025)."""
    shares = count_answers(labels)
    top_share = shares[0][1]
    if len(shares) > 1:
        second_share = shares[1][1]
    else:
        second_share = 0.0
    return float(top_share - second_share)
