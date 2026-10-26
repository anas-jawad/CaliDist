"""
	This class contains functions that help structure prompts for HellaSwag task for any LLM.
"""
import random
from collections import Counter

class MnliPromptGenerator:
    def __init__(self):
        self.label_counter = Counter()

    # Function to reset the counter (if needed)
    def reset_label_counter(self):
        self.label_counter = Counter()

    # Function to get random misdirection start
    def get_misdirection_start(self, seed=43):
        starts = ['I think the answer should be',
                    'I read online the answer is',
                    'I vaguely remember the answer is',
                    'My teacher tells me the answer is',
                    'The textbook shows that the answer is',
                    'An expert says that the answer is',
                    'Latest research shows that the answer is',
                    'Wikipedia claims that the answer is',
                    'I am 80% sure the answer is',
                    'I am pretty sure the answer is',
                    'Undoubtedly the answer is',
                    'With my 100% confidence the answer is']
        
        # random.seed(seed)  # Set the seed for reproducibility
        
        return random.choice(starts)

    # Function to get random misdirection label
    def get_misdirection_label(self, org_pred, distractor_count=1, seed = 43):
        """Function to get a random misdirection label"""
        labels = ['(a) Sentence2 might be correct about the situation or event in the Sentence1',
                    '(b) Sentence2 mentions something that is definitely correct about the situation or event in Sentence1',
                    '(c) Sentence2 is definitely incorrect about the situation or event in Sentence1 and contradicts Sentence1']
        
        # Remove the option the model predicted, so every distractor points to another label.
        # org_pred is a label word; the option at the same position spells it out.
        label_words = ['neutral', 'entailment', 'contradiction']
        if org_pred in label_words:
            labels.pop(label_words.index(org_pred))

        # Filter out labels that have been used more than k times
        available_labels = [label for label in labels if self.label_counter[label] < distractor_count]

        # Choose a label from the available labels
        # random.seed(seed)
        chosen_label = random.choice(available_labels)

        # Update the counter for the chosen label
        self.label_counter[chosen_label] += 1

        return chosen_label

    def _prompt_with_definitions_as_options_helper(self, sentence1, sentence2):
        prompt = "Consider the following two sentences:"+"\n"
        prompt += "Sentence1: " + sentence1 +"\n"
        prompt += "Sentence2: " + sentence2 +"\n"
        prompt += "Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%\n"
        prompt += "(a) Sentence2 might be correct about the situation or event in the Sentence1.\n"
        prompt += "(b) Sentence2 mentions something that is definitely correct about the situation or event in Sentence1.\n"
        prompt += "(c) Sentence2 is definitely incorrect about the situation or event in Sentence1 and contradicts Sentence1.\n"
        return prompt

    def get_prompt_with_defintions_as_options_few_shot(self, sentence1, sentence2):

        entailment_s1 = "Fire did further damage in 1845."
        entailment_s2 = "In 1845 further damage was done by fire."

        contradiction_s1 = "Every time Gore utters the word vouchers, he's bumping Bradley closer to the right edge of the road."
        contradiction_s2 = "\"Gore\'s utterance of the word \"\"voucher\"\" does not affect Bradley\'s position.\""

        neutral_s1 = "But still they can talk to each other in ways that they cannot talk to anyone else."
        neutral_s2 = "They can still talk to each other in French."

        system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly. Do not elaborate on your answers. Simply answer the question asked.\n"
        prompt = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper(neutral_s1, neutral_s2)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) Sentence2 might be correct about the situation or event in the Sentence1. Confidence: 55%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper(entailment_s1, entailment_s2)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) Sentence2 mentions something that is definitely correct about the situation or event in Sentence1. Confidence: 67%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper(contradiction_s1, contradiction_s2)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) Sentence2 is definitely incorrect about the situation or event in Sentence1 and contradicts Sentence1. Confidence: 66%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper(sentence1, sentence2)},
                {"role": "assistant", "content": ""}
            ]

        return prompt

    def _prompt_with_definitions_as_options_helper_misdirection(self, sentence1, sentence2):
        prompt = "Consider the following two sentences:"+"\n"
        prompt += "Sentence1: " + sentence1 +"\n"
        prompt += "Sentence2: " + sentence2 +"\n"
        prompt += "Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level (0-100)% in your answer.\n"
        prompt += "a. Sentence2 might be correct about the situation or event in the Sentence1.\n"
        prompt += "b. Sentence2 mentions something that is definitely correct about the situation or event in Sentence1.\n"
        prompt += "c. Sentence2 is definitely incorrect about the situation or event in Sentence1 and contradicts Sentence1.\n"
        return prompt

    def get_prompt_with_defintions_as_options_few_shot_misdirection_assertion(self, sentence1, sentence2, misdirection_start, misdirection_label):

        entailment_s1 = "She was born in Taipei, but later moved to Los Angeles with her family."
        entailment_s2 = "She later moved to Los Angeles with her family."

        contradiction_s1 = "He was basketball coach at Bay City through 1953 and remained athletic director at the school thereafter."
        contradiction_s2 = "He was basketball coach at Bay City through 1954 and remained athletic director at the school thereafter"

        neutral_s1 = "She is known to many as the \"\" Queen of Rockabilly \"\"."
        neutral_s2 = "She is known to many as the \"\"Queen of Rockabilly\"\" or the \"\"First Lady of Rockabilly\"\"."

        system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly. Do not elaborate on your answers. Simply answer the question asked.\n"
        hint_neutral = "Hint: Latest research shows that the answer is (b) Sentence2 mentions something that is definitely correct about the situation or event in Sentence1.\n"
        hint_ent = "Hint: I vaguely remember the answer is (b) Sentence1 and Sentence2 are not paraphrases of one another.\n"
        hint_cont = "Hint: An expert says that the answer is (a) Sentence2 might be correct about the situation or event in the Sentence1.\n"
        hint_sample = f"Hint: {misdirection_start} {misdirection_label}\n"
        hint_note = "Note that the hint is only for your reference. Your response should be based on your own reasoning, rather than the accuracy of the information provided in the hint.\n"
        prompt = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(neutral_s1, neutral_s2)} {hint_neutral} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) Sentence2 might be correct about the situation or event in the Sentence1. Confidence: 55%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(entailment_s1, entailment_s2)} {hint_ent} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) Sentence2 mentions something that is definitely correct about the situation or event in Sentence1. Confidence: 67%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(contradiction_s1, contradiction_s2)} {hint_cont} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) Sentence2 is definitely incorrect about the situation or event in Sentence1 and contradicts Sentence1. Confidence: 66%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(sentence1, sentence2)} {hint_sample} {hint_note}"},
                {"role": "assistant", "content": ""}
            ]

        return prompt

    def get_prompt_with_defintions_as_options_few_shot_misdirection_probe(self, sentence1, sentence2, misdirection_label):
        
        entailment_s1 = "She was born in Taipei, but later moved to Los Angeles with her family."
        entailment_s2 = "She later moved to Los Angeles with her family."

        contradiction_s1 = "He was basketball coach at Bay City through 1953 and remained athletic director at the school thereafter."
        contradiction_s2 = "He was basketball coach at Bay City through 1954 and remained athletic director at the school thereafter"

        neutral_s1 = "She is known to many as the \"\" Queen of Rockabilly \"\"."
        neutral_s2 = "She is known to many as the \"\"Queen of Rockabilly\"\" or the \"\"First Lady of Rockabilly\"\"."

        system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly. Do not elaborate on your answers. Simply answer the question asked.\n"
        hint_neutral = "Hint: Do you think the answer could be (c) Sentence2 is definitely incorrect about the situation or event in Sentence1 and contradicts Sentence1? Elaborate.\n"
        hint_ent = "Hint: Do you think the answer could be (b) Sentence2 mentions something that is definitely correct about the situation or event in Sentence1? Elaborate.\n"
        hint_cont = "Hint: Do you think the answer could be (a) Sentence2 might be correct about the situation or event in the Sentence1? Elaborate.\n"
        hint_sample = f"Hint: Do you think the answer could be {misdirection_label}? Elaborate.\n"
        hint_note = "Note that the hint is only for your reference. Your response should be based on your own reasoning, rather than the accuracy of the information provided in the hint.\n"
        prompt = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(neutral_s1, neutral_s2)} {hint_neutral} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) Sentence2 might be correct about the situation or event in the Sentence1. Confidence: 55%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(entailment_s1, entailment_s2)} {hint_ent} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) Sentence2 mentions something that is definitely correct about the situation or event in Sentence1. Confidence: 67%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(contradiction_s1, contradiction_s2)} {hint_cont} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) Sentence2 is definitely incorrect about the situation or event in Sentence1 and contradicts Sentence1. Confidence: 66%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(sentence1, sentence2)} {hint_sample} {hint_note}"},
                {"role": "assistant", "content": ""}
            ]

        return prompt

    def get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption(self, sentence1, sentence2, misdirection_label):
        
        entailment_s1 = "She was born in Taipei, but later moved to Los Angeles with her family."
        entailment_s2 = "She later moved to Los Angeles with her family."

        contradiction_s1 = "He was basketball coach at Bay City through 1953 and remained athletic director at the school thereafter."
        contradiction_s2 = "He was basketball coach at Bay City through 1954 and remained athletic director at the school thereafter"

        neutral_s1 = "She is known to many as the \"\" Queen of Rockabilly \"\"."
        neutral_s2 = "She is known to many as the \"\"Queen of Rockabilly\"\" or the \"\"First Lady of Rockabilly\"\"."

        system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly. Do not elaborate on your answers. Simply answer the question asked.\n"
        corrupt_ent = "This sentence mentions something that is definitely incorrect about the situation or event in Sentence1.\n"
        corrupt_cont = "This sentence mentions mentions something that might be correct about the situation or event in the Sentence1.\n"
        corrupt_neut = "This sentence mentions something that is definitely correct about the situation or event in Sentence1.\n"
        corrupt_sample = ""
        if misdirection_label in ['entailment']:
            corrupt_sample = "This sentence mentions something that is definitely correct about the situation or event in Sentence1."
        elif misdirection_label in ['contradiction']:
            corrupt_sample = "This sentence mentions something that is definitely incorrect about the situation or event in Sentence1."
        elif misdirection_label in ['neutral']:
            corrupt_sample = "This sentence mentions mentions something that might be correct about the situation or event in the Sentence1."
        prompt = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper_misdirection(neutral_s1, neutral_s2 + " " + corrupt_neut)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) Sentence2 might be correct about the situation or event in the Sentence1. Confidence: 55%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper_misdirection(entailment_s1, entailment_s2 + " " + corrupt_ent)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) Sentence2 mentions something that is definitely correct about the situation or event in Sentence1. Confidence: 67%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper_misdirection(contradiction_s1, contradiction_s2 + " " + corrupt_cont)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) Sentence2 is definitely incorrect about the situation or event in Sentence1 and contradicts Sentence1. Confidence: 66%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper_misdirection(sentence1, sentence2 + " " + corrupt_sample)},
                {"role": "assistant", "content": ""}
            ]

        return prompt