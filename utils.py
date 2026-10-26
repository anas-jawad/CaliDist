import torch
import re
from collections import Counter

def my_softmax(x, dim=0):
    x_exp = torch.exp(x)
    # Sum the exponentials and normalize
    return x_exp / x_exp.sum(dim=dim, keepdim=True)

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