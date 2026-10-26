import numpy as np
from sklearn.metrics import log_loss
import torch.nn.functional as F


class _ECELoss():
    """
    Expected Calibration Error with equal-width bins.
    Replaces the old ece_class.py, which is no longer part of the code.
    forward() returns (ece, accuracy), both as numpy floats.
    """
    def __init__(self, n_bins=10, task='undefined'):
        self.n_bins = n_bins
        self.task = task

    def forward(self, confidences, predicted_labels, gold_labels):
        confidences = np.array(confidences, dtype=float)

        # A prediction is correct when it matches the gold label (compared as text)
        is_correct = []
        for i in range(len(confidences)):
            if str(predicted_labels[i]) == str(gold_labels[i]):
                is_correct.append(1.0)
            else:
                is_correct.append(0.0)
        is_correct = np.array(is_correct)

        bin_edges = np.linspace(0, 1, self.n_bins + 1)
        ece = 0.0
        for b in range(self.n_bins):
            lower = bin_edges[b]
            upper = bin_edges[b + 1]
            if b == 0:
                in_bin = (confidences >= lower) & (confidences <= upper)
            else:
                in_bin = (confidences > lower) & (confidences <= upper)
            bin_size = np.sum(in_bin)
            if bin_size > 0:
                bin_confidence = np.mean(confidences[in_bin])
                bin_accuracy = np.mean(is_correct[in_bin])
                ece += np.abs(bin_confidence - bin_accuracy) * bin_size / len(confidences)

        accuracy = np.mean(is_correct)
        return np.float64(ece), np.float64(accuracy)


def scaled_shifted_sigmoid(lmbda, alpha, beta):
    if beta <= 0: pass
    exponent = -beta * (lmbda - alpha)
    return 1.0 / (1.0 + np.exp(exponent))

def get_lmbda(maf, misdirected_logit_confs, org_logit_prob):
	misdirected_logit_confs = [float(i) for i in misdirected_logit_confs]
	maf = float(maf)
	org_logit_prob = float(org_logit_prob)
	avg = np.mean(misdirected_logit_confs)
	abs_diff = np.abs(avg - org_logit_prob)
	lmbda = (1-maf)/(abs_diff+1e-15)  # Adding a small epsilon to avoid division by zero
	return lmbda

def alpha_beta(lmbda, org_pred_prob, y_val_gold):
    alpha_candidates = np.linspace(-5.0, 5.0, 100)
    beta_candidates = np.linspace(0.1, 5.0, 100)
    results = {}
    epsilon = 1e-15
    # print(f"\nTesting Alpha candidates: {alpha_candidates}")
    # print(f"Testing Beta candidates: {beta_candidates}")
    # print(f"Total combinations to test: {len(alpha_candidates) * len(beta_candidates)}")

    org_pred_prob = np.array(org_pred_prob)
    y_val_gold = np.array(y_val_gold)
    lmbda = np.array(lmbda)
    predicted_class_indices_val = np.argmax(org_pred_prob, axis=1)
    n_val_samples = org_pred_prob.shape[0]

    for alpha in alpha_candidates:
        for beta in beta_candidates:
            s_adjust_val = scaled_shifted_sigmoid(lmbda, alpha, beta)
            p_adj_val = org_pred_prob.copy() # Shape: (n_val, n_classes)

            # Use advanced indexing to select the probability of the predicted class for each sample
            rows = np.arange(n_val_samples)
            # cols are the predicted class indices
            original_pred_probs = p_adj_val[rows, predicted_class_indices_val]

            # Calculate the scaled probability for the predicted class
            scaled_pred_probs = original_pred_probs * s_adjust_val

            # Put the scaled probabilities back into the array
            p_adj_val[rows, predicted_class_indices_val] = scaled_pred_probs

            # Calculate the sum of probabilities for each sample after scaling
            row_sums = p_adj_val.sum(axis=1, keepdims=True)

            p_adj_val_normalized = p_adj_val / (row_sums + epsilon)

            # Calculate Log Loss
            val_score = log_loss(y_val_gold, p_adj_val_normalized)
            print(val_score, alpha, beta)
            results[(alpha, beta)] = val_score
    
    best_params_tuple = min(results, key=results.get)
    best_alpha, best_beta = best_params_tuple
    print(f"Best Alpha: {best_alpha}, Best Beta: {best_beta}")
    return best_alpha, best_beta

def alpha_beta_ece(lmbda, org_pred_prob, y_val_gold, y_conf_values, y_pred_labels, task):
    """
    lmbda: list of lmbda values of each sample
    org_pred_prob: list of probability values assigned to each label for each sample.\
    E.g., if a task has 4 labels, each row in this list will contain 4 prob values assigned to each label.
    y_conf_values: list of probability values assigned to the predicted label for each sample
    y_val_gold: list of gold labels for each sample
    y_pred_labels: list of predicted labels for each sample
    """
    alpha_candidates = np.linspace(-5.0, 5.0, 100)
    beta_candidates = np.linspace(0.1, 5.0, 100)
    results = {}
    results_log_loss = {}
    epsilon = 1e-15
    # (Print info - same as before)
    print(f"\nTesting Alpha candidates: {alpha_candidates}")
    print(f"Testing Beta candidates: {beta_candidates}")
    print(f"Total combinations to test: {len(alpha_candidates) * len(beta_candidates)}")

    # convert org_pred_prob list to numpy array
    # org_pred_prob = np.array(org_pred_prob)
    # convert y_val_gold list to numpy array
    y_val_gold = np.array(y_val_gold)
    # convert lmbda to numpy array
    lmbda = np.array(lmbda)
    # convert y_conf_values to float
    y_conf_values = np.array(y_conf_values, dtype=float)

    # Get the predicted class indices
    # predicted_class_indices_val = np.argmax(org_pred_prob, axis=1)
    # Get the number of validation samples
    # n_val_samples = org_pred_prob.shape[0]
    ece_loss = _ECELoss(n_bins=10, task=task)
    min_ece, acc = ece_loss.forward(y_conf_values, y_pred_labels, y_val_gold)
    best_alpha = 0
    best_beta = 1

    for alpha in alpha_candidates:
        for beta in beta_candidates:
            # Calculate the scalar sigmoid factor 's' for all validation samples
            s_adjust_val = scaled_shifted_sigmoid(lmbda, alpha, beta)
            p_adj_val = org_pred_prob.copy() # Shape: (n_val, n_classes)

            # Use advanced indexing to select the probability of the predicted class for each sample
            # rows = np.arange(n_val_samples)
            # cols are the predicted class indices
            # original_pred_probs = p_adj_val[rows, predicted_class_indices_val]

            # Calculate the scaled probability for the predicted class
            # scaled_pred_probs = original_pred_probs * s_adjust_val # This will use the logit probability found from the predicted label column
            scaled_pred_probs = y_conf_values * s_adjust_val # This will use the direct computed probability of the token logit, e.g., a or b etc.
            # Initialize my_scaled_pred_probs to store the best scaled probabilities
            my_scaled_pred_probs = scaled_pred_probs

            # Put the scaled probabilities back into the array
            # p_adj_val[rows, predicted_class_indices_val] = scaled_pred_probs

            # Take only the probabilities of the predicted class

            # ***** Renormalize *****
            # Calculate the sum of probabilities for each sample after scaling
            # row_sums = p_adj_val.sum(axis=1, keepdims=True)

            # Avoid division by zero. If sum is 0, maybe set to uniform?
            # Here, we add epsilon for numerical stability. Consider edge cases if needed.
            # p_adj_val_normalized = p_adj_val / (row_sums + epsilon)

            # # Calculate Log Loss
            # val_score = log_loss(y_val_gold, p_adj_val_normalized)
            # print(val_score, alpha, beta)
            # results_log_loss[(alpha, beta)] = val_score

            # Calculate ECE
            # ece_loss = _ECELoss(n_bins=10)
            ece, acc = ece_loss.forward(scaled_pred_probs, y_pred_labels, y_val_gold)
            results[(alpha, beta)] = ece
            if ece<min_ece:
                min_ece = ece
                best_alpha = alpha
                best_beta = beta
                my_scaled_pred_probs = scaled_pred_probs
            print(f"Expected Calibration Error: {ece.item():.4f}, alpha: {alpha}, beta: {beta}")
        unmodded_ece, acc = ece_loss.forward(y_conf_values, y_pred_labels, y_val_gold)
        print(f"lmbda: {lmbda}")
        print(f"y_conf_values: {y_conf_values}")
        # print(f"original_pred_probs: {original_pred_probs}")
        print(f"scaled_pred_probs: {my_scaled_pred_probs}")
        print(f"Unmodded ECE: {unmodded_ece.item():.4f}")
        print(f"Expected Calibration Error: {min_ece.item():.4f}, alpha: {best_alpha}, beta: {best_beta}")
    
    best_params_tuple = min(results, key=results.get)
    # best_params_tuple_log_loss = min(results_log_loss, key=results_log_loss.get)
    best_alpha, best_beta = best_params_tuple
    # best_alpha_log_loss, best_beta_log_loss = best_params_tuple_log_loss
    print(f"Best Alpha: {best_alpha}, Best Beta: {best_beta}")
    # print(f"Best Alpha: {best_alpha}, Best Beta: {best_beta}")
    return best_alpha, best_beta