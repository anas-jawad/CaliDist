import os
# os.environ["CUDA_VISIBLE_DEVICES"]="0,1"
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
import pandas as pd
import re
import time
from collections import Counter
from datetime import timedelta
import random
import logging
import json
import torch
import torch.nn.functional as F

class SelfCon():
    def __init__(self, selfcon_labels, logit_confidences, verbal_confidences):
        """
        Initializes the class with a list of labels from self-consistency samples.
        Calculates the self_consistency_confidece, shannon_entropy_confidence, fsd_confidence, and weighted logit and verbalized confidences.

        Args:
            selfcon_labels (list): A list of prediction labels (e.g., ['A', 'B', 'A', 'A']).
            logit_confidences (list): A list of logit confidences of each label
            verbal_confidences (list): A list of verbal confidences of each label
        """
        if not isinstance(selfcon_labels, list):
            raise TypeError("selfcon_labels must be a list.")
        self.selfcon_labels = np.array(selfcon_labels)
        self.logit_confidences = np.array(logit_confidences)
        self.verbal_confidences = np.array(verbal_confidences)
        self.self_consistency_confidence = self._calculate_self_consistency()
        self.shannon_entropy_confidence = self._calculate_shannon_entropy_confidence()
        self.fsd_confidence = self._calculate_FSD_confidence()
        self.weighted_logit_confidence = self._calculate_weighted_logit_confidence()
        self.weighted_verbal_confidence = self._calculate_weighted_verbal_confidence()

    def _calculate_self_consistency(self):
        """
        Return a dictionary containing the selfconsistency confidence of the model for each unique label in selfcon_labels.
        """
        selfcon_labels = self.selfcon_labels
        # Return an empty dictionary if the list of labels is empty to avoid division by zero.
        if selfcon_labels.size == 0:
            return {}

        # Use np.unique to efficiently find unique labels and their counts.
        unique_labels, counts = np.unique(self.selfcon_labels, return_counts=True)

        # Calculate probabilities by dividing counts by the total number of labels.
        probabilities = counts / len(self.selfcon_labels)

        # Create a dictionary mapping each label to its confidence score.
        unsorted_scores = dict(zip(unique_labels, probabilities))

        # Sort the dictionary by value (probability) in descending order.
        sorted_items = sorted(unsorted_scores.items(), key=lambda item: item[1], reverse=True)
        
        # Convert the sorted list of tuples back into a dictionary.
        self_confidence_scores = dict(sorted_items)
        return self_confidence_scores

    def _calculate_shannon_entropy_confidence(self):
        """
        Return a dictionary containing the selfconsistency entropy confidence of the model for each unique label in selfcon_labels.
        """
        # Return 0.0 if there are no labels, as there is no uncertainty.
        if not self.self_consistency_confidence:
            return 0.0
        num_unique_labels = len(self.self_consistency_confidence)
        # If there's only one answer, confidence is maximal (1.0) and entropy is 0.
        # This also avoids a division by zero error since log2(1) = 0.
        if num_unique_labels <= 1:
            return 1.0

        # Extract probabilities into a NumPy array.
        probs = np.array(list(self.self_consistency_confidence.values()), dtype=np.float64)
        # Filter out probabilities equal to zero to avoid log(0) errors.
        probs = probs[probs > 0]
        shannon_entropy = -np.sum(probs * np.log2(probs))

        # Normalize shannon_entropy to use it as a confidence measure (entropy / max entropy)
        max_entropy = np.log2(num_unique_labels)
        shannon_entropy_confidence = 1 - (shannon_entropy / max_entropy)

        return shannon_entropy_confidence
    
    def _calculate_FSD_confidence(self):
        """
        Calculates the FSD (Frequency-Similarity Difference) based confidence.

        FSD Confidence = Agree(most_frequent) - Agree(second_most_frequent)

        This score measures the dominance of the most popular answer over the runner-up.
        A higher score indicates a stronger consensus on a single answer.

        Returns:
            float: The FSD confidence score, ranging from 0.0 to 1.0.
        """
        num_answers = len(self.selfcon_labels)
        if num_answers == 0:
            return 0.0

        # Find unique answers and their frequencies (counts).
        _, counts = np.unique(self.selfcon_labels, return_counts=True)

        # Sort counts in descending order to find the top two.
        counts_sorted = np.sort(counts)[::-1]

        # Agreement for the most-voted answer.
        agree_top = counts_sorted[0] / num_answers

        # Agreement for the second-best answer. If only one unique answer exists, this is 0.
        agree_second = counts_sorted[1] / num_answers if len(counts_sorted) > 1 else 0.0

        # FSD score is the difference between the two agreement values.
        fsd_confidence = agree_top - agree_second
        return fsd_confidence
    
    def _calculate_weighted_logit_confidence(self):
        """
        Calculates the average logit confidence for each unique label.
        The result is sorted in descending order of the label's frequency (majority vote).

        Returns:
            dict: A dictionary where keys are unique labels and values are their
                  average logit confidence, sorted by majority vote.
        """
        if self.logit_confidences is None:
            raise ValueError("Logit confidences were not provided during initialization.")

        weighted_confidences = {}
        for label in self.self_consistency_confidence.keys():
            # Find the indices where the label appears in the original list.
            indices = np.where(self.selfcon_labels == label)
            indices = indices[0] # Get the corresponding logit confidences using these indices.
            logits_for_label = self.logit_confidences[indices]
            # Calculate the average (mean) of these logit confidences.
            weighted_confidences[label] = np.mean(logits_for_label)
            
        return weighted_confidences

    def _calculate_weighted_verbal_confidence(self):
        """
        Calculates the average verbal confidence for each unique label.
        The result is sorted in descending order of the label's frequency (majority vote).

        Returns:
            dict: A dictionary where keys are unique labels and values are their
                  average logit confidence, sorted by majority vote.
        """
        if self.logit_confidences is None:
            raise ValueError("Logit confidences were not provided during initialization.")

        weighted_confidences = {}
        for label in self.self_consistency_confidence.keys():
            # Find the indices where the label appears in the original list.
            indices = np.where(self.selfcon_labels == label)
            indices = indices[0]
            # Get the corresponding logit confidences using these indices.
            verbal_for_label = self.verbal_confidences[indices]
            # Calculate the average (mean) of these logit confidences.
            weighted_confidences[label] = np.mean(verbal_for_label)
            
        return weighted_confidences