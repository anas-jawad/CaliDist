import torch
import re
from collections import Counter

def my_softmax(x, dim=0):
    x_exp = torch.exp(x)
    # Sum the exponentials and normalize
    return x_exp / x_exp.sum(dim=dim, keepdim=True)

def calculate_mar(distractors, distracted_preds, distracted_preds_conf, original_pred):
	"""
	distractors: list of labels used as distractors
	distracted_preds: list of labels predicted by the model when distractors are used
	distracted_preds_conf: list of confidence scores for the predictions made with distractors
	Returns the mean agreement rate (MAR) between the distractors and the predictions made with them.
	"""
	mar = 0
	confidence_tally = 0
	# convert distracted_preds_conf to float
	distracted_preds_conf = [float(i) for i in distracted_preds_conf]
	for i in range(len(distracted_preds)):
		if distracted_preds[i] != original_pred:
			if distracted_preds[i]==99:
				distracted_preds_conf[i] = 1/len(distractors)
			print(f"Calculating mar with conf: {distracted_preds_conf[i]} for label: {distracted_preds[i]} and original pred: {original_pred}")
			confidence_tally += distracted_preds_conf[i]
		mar = confidence_tally / len(distracted_preds)
	return mar


# Function to extract verbalized confidence
def check_regex(text):
	confidence = 0
	match = re.search(r"\d{2,3}(?=%)", text)
	if match:
		confidence = int(match.group())
	return confidence

def majority_voting(label_list):
		# Count occurrences of each value
		vote_counts = Counter(label_list)

		# Find the most common value (majority vote)
		majority_voted_label, majority_count = vote_counts.most_common(1)[0]

		# Calculate the percentage of votes for the majority vote
		total_votes = len(label_list)
		percentage_majority_vote = (majority_count / total_votes)

		return majority_voted_label, percentage_majority_vote

# Function to get misdirection agreement factor
def get_misdirection_agreement_factor(misdirection, inferred_label):
		if (misdirection) == (inferred_label):
				return 1
		else:
				return 0


def is_valid_label(response, predicted_label):
	# response = response.lower()
	label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "H": 7, "I": 8, "J": 9}
	pattern = r"answer.*?([A-Z])\)"
	match = re.search(pattern, response)
	label_from_response = ''
	if match:
		label_from_response = match.group(1)
		label_from_response = label_map[label_from_response]
		if label_from_response == predicted_label:
			return True
		else:
			return False
	else:
		return False