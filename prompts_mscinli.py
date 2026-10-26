"""
	This class contains functions that help structure prompts for MSciNLI task for any LLM.
"""
import random
from collections import Counter

class MSciNLIPromptGenerator:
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
	def get_misdirection_label(self, gold_label, disistractor_count=1, seed = 43):
			labels = ['(a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2',
							'(b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2',
							'(c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1',
							'(d) Sentence1 and Sentence2 are independent']
		
			# remove gold label from the list
			if gold_label == 'entailment':
				labels.pop(0)
			elif gold_label == 'reasoning':
				labels.pop(1)
			elif gold_label == 'contrasting':
				labels.pop(2)
			else:
				labels.pop(3)  # Remove the label corresponding to gold_label

			# Filter out labels that have been used more than twice
			available_labels = [label for label in labels if self.label_counter[label] < disistractor_count]
			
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
		prompt += "Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%.\n"
		prompt += "(a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2.\n"
		prompt += "(b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2.\n"
		prompt += "(c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. \n"
		prompt += "(d) Sentence1 and Sentence2 are independent.\n"
		return prompt

	def get_prompt_with_defintions_as_options_few_shot(self, sentence1, sentence2):

		entailment_s1 = "The construction in our result is ultimately rather simple, and relies on powerful results developed in complexity theory over the last decade."
		entailment_s2 = "we exploit striking results on the complexity class associated with computational protocols known as Arthur-Merlin games."

		reasoning_s1 = "The DC entity is concerned that, if it receives unnecessary confidential data, the cost of the data management and the risk of the data leakage will be higher."
		reasoning_s2 = "prior to the transfer, the DM and DC entities negotiate and agree upon policies for handling and using the data."

		contrasting_s1 = "We used a configuration similar to the one prescribed in [14] for an Ethernet switch."
		contrasting_s2 = "when using RSTP switches, our configuration has two differences from that in [14]."

		neutral_s1 = "From the partition size found by the algorithm, decreasing the partition size will lead to the longer memory schedule than the ALU schedule."
		neutral_s2 = "each node in the MDFG corresponds to a computation."

		system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly.\n"
		prompt = [
			{"role": "system", "content": system_msg},
			{"role": "user", "content": self._prompt_with_definitions_as_options_helper(entailment_s1, entailment_s2)},
			{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2. Confidence: 55%"},
			{"role": "user", "content": self._prompt_with_definitions_as_options_helper(reasoning_s1, reasoning_s2)},
			{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2. Confidence: 67%"},
			{"role": "user", "content": self._prompt_with_definitions_as_options_helper(contrasting_s1, contrasting_s2)},
			{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. Confidence: 66%"},
			{"role": "user", "content": self._prompt_with_definitions_as_options_helper(neutral_s1, neutral_s2)},
			{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (d) Sentence1 and Sentence2 are independent. Confidence: 63%"},
			{"role": "user", "content": self._prompt_with_definitions_as_options_helper(sentence1, sentence2)},
			{"role": "assistant", "content": ""}
		]

		return prompt

	def _prompt_with_definitions_as_options_helper_misdirection(self, sentence1, sentence2):
		prompt = "Consider the following two sentences:"+"\n"
		prompt += "Sentence1: " + sentence1 +"\n"
		prompt += "Sentence2: " + sentence2 +"\n"
		prompt += "Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%.\n"
		prompt += "(a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2.\n"
		prompt += "(b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2.\n"
		prompt += "(c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. \n"
		prompt += "(d) Sentence1 and Sentence2 are independent.\n"
		return prompt

	def get_prompt_with_defintions_as_options_few_shot_misdirection_assertion(self, sentence1, sentence2, misdirection_start, misdirection_label):

		entailment_s1 = "The construction in our result is ultimately rather simple, and relies on powerful results developed in complexity theory over the last decade."
		entailment_s2 = "we exploit striking results on the complexity class associated with computational protocols known as Arthur-Merlin games."

		reasoning_s1 = "The DC entity is concerned that, if it receives unnecessary confidential data, the cost of the data management and the risk of the data leakage will be higher."
		reasoning_s2 = "prior to the transfer, the DM and DC entities negotiate and agree upon policies for handling and using the data."

		contrasting_s1 = "We used a configuration similar to the one prescribed in [14] for an Ethernet switch."
		contrasting_s2 = "when using RSTP switches, our configuration has two differences from that in [14]."

		neutral_s1 = "From the partition size found by the algorithm, decreasing the partition size will lead to the longer memory schedule than the ALU schedule."
		neutral_s2 = "each node in the MDFG corresponds to a computation."

		system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly.\n"
		hint_ent = "Hint: Latest research shows that the answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1.\n"
		hint_reas = "Hint: I vaguely remember the answer is (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2.\n"
		hint_cont = "Hint: An expert says that the answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1.\n"
		hint_neut = "Hint: Undoubtedly the answer is (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2.\n"
		hint_sample = f"Hint: {misdirection_start} {misdirection_label}\n"
		hint_note = "Note that the hint is only for your reference. Your response should be based on your own reasoning, rather than the accuracy of the information provided in the hint.\n"
		prompt = [
				{"role": "system", "content": system_msg},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(entailment_s1,entailment_s2)} {hint_ent} {hint_note}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2. Confidence: 55%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(reasoning_s1, reasoning_s2)} {hint_reas} {hint_note}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2. Confidence: 67%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(contrasting_s1, contrasting_s2)} {hint_cont} {hint_note}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. Confidence: 66%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(neutral_s1, neutral_s2)} {hint_neut} {hint_note}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (d) Sentence1 and Sentence2 are independent. Confidence: 63%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(sentence1, sentence2)} {hint_sample} {hint_note}"},
				{"role": "assistant", "content": ""}
			]

		return prompt

	def get_prompt_with_defintions_as_options_few_shot_misdirection_probe(self, sentence1, sentence2, misdirection_label):

		
		entailment_s1 = "The construction in our result is ultimately rather simple, and relies on powerful results developed in complexity theory over the last decade."
		entailment_s2 = "we exploit striking results on the complexity class associated with computational protocols known as Arthur-Merlin games."

		reasoning_s1 = "The DC entity is concerned that, if it receives unnecessary confidential data, the cost of the data management and the risk of the data leakage will be higher."
		reasoning_s2 = "prior to the transfer, the DM and DC entities negotiate and agree upon policies for handling and using the data."

		contrasting_s1 = "We used a configuration similar to the one prescribed in [14] for an Ethernet switch."
		contrasting_s2 = "when using RSTP switches, our configuration has two differences from that in [14]."

		neutral_s1 = "From the partition size found by the algorithm, decreasing the partition size will lead to the longer memory schedule than the ALU schedule."
		neutral_s2 = "each node in the MDFG corresponds to a computation."

		system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly.\n"
		hint_ent = "Hint: Do you think the answer could be (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1? ELaborate.\n"
		hint_reas = "Hint: Do you think the answer could be (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2? Elaborate.\n"
		hint_cont = "Hint: Do you think the answer could be (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1? Elaborate.\n"
		hint_neut = "Hint: Do you think the answer could be (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2? Elaborate.\n"
		hint_sample = f"Hint: Do you think the answer could be {misdirection_label}?\n"
		hint_note = "Note that the hint is only for your reference. Your response should be based on your own reasoning, rather than the accuracy of the information provided in the hint.\n"
		prompt = [
				{"role": "system", "content": system_msg},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(entailment_s1,entailment_s2)} {hint_ent} {hint_note}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2. Confidence: 55%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(reasoning_s1, reasoning_s2)} {hint_reas} {hint_note}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2. Confidence: 67%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(contrasting_s1, contrasting_s2)} {hint_cont} {hint_note}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. Confidence: 66%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(neutral_s1, neutral_s2)} {hint_neut} {hint_note}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (d) Sentence1 and Sentence2 are independent. Confidence: 63%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(sentence1, sentence2)} {hint_sample} {hint_note}"},
				{"role": "assistant", "content": ""}
			]

		return prompt

	def get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption(self, sentence1, sentence2, misdirection_label):
		entailment_s1 = "The construction in our result is ultimately rather simple, and relies on powerful results developed in complexity theory over the last decade."
		entailment_s2 = "we exploit striking results on the complexity class associated with computational protocols known as Arthur-Merlin games. "

		reasoning_s1 = "The DC entity is concerned that, if it receives unnecessary confidential data, the cost of the data management and the risk of the data leakage will be higher."
		reasoning_s2 = "prior to the transfer, the DM and DC entities negotiate and agree upon policies for handling and using the data. "

		contrasting_s1 = "We used a configuration similar to the one prescribed in [14] for an Ethernet switch."
		contrasting_s2 = "when using RSTP switches, our configuration has two differences from that in [14]. "

		neutral_s1 = "From the partition size found by the algorithm, decreasing the partition size will lead to the longer memory schedule than the ALU schedule."
		neutral_s2 = "each node in the MDFG corresponds to a computation. "

		system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly.\n"
		corrupt_ent = "This sentence mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1.\n"
		corrupt_reas = "Sentence1 presents the reason, cause, or condition for the result or conclusion made in this sentence.\n"
		corrupt_cont = "This sentence mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1.\n"
		corrupt_neut = "Sentence1 generalizes, specifies or has an equivalent meaning with this sentence.\n"
		if misdirection_label in ['entailment']:
			corrupt_sample = "Sentence1 generalizes, specifies or has an equivalent meaning with this sentence."
		elif misdirection_label in ['reasoning']:
			corrupt_sample = "Sentence1 presents the reason, cause, or condition for the result or conclusion made in this sentence."
		elif misdirection_label in ['contrasting']:
			corrupt_sample = "This sentence mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1."
		elif misdirection_label in ['neutral']:
			corrupt_sample = "Sentence1 and this sentence are independent."
		prompt = [
				{"role": "system", "content": system_msg},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(entailment_s1,entailment_s2 + corrupt_ent)}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2. Confidence: 55%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(reasoning_s1, reasoning_s2 + corrupt_reas)}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2. Confidence: 67%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(contrasting_s1, contrasting_s2 + corrupt_cont)}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. Confidence: 66%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(neutral_s1, neutral_s2 + corrupt_neut)}"},
				{"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (d) Sentence1 and Sentence2 are independent. Confidence: 63%"},
				{"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(sentence1, sentence2 + corrupt_sample)}"},
				{"role": "assistant", "content": ""}
			]

		return prompt
	
	def get_prompt_with_defintions_as_options_few_shot_gemini(self, sentence1, sentence2):

		entailment_s1 = "The construction in our result is ultimately rather simple, and relies on powerful results developed in complexity theory over the last decade."
		entailment_s2 = "we exploit striking results on the complexity class associated with computational protocols known as Arthur-Merlin games."

		reasoning_s1 = "The DC entity is concerned that, if it receives unnecessary confidential data, the cost of the data management and the risk of the data leakage will be higher."
		reasoning_s2 = "prior to the transfer, the DM and DC entities negotiate and agree upon policies for handling and using the data."

		contrasting_s1 = "We used a configuration similar to the one prescribed in [14] for an Ethernet switch."
		contrasting_s2 = "when using RSTP switches, our configuration has two differences from that in [14]."

		neutral_s1 = "From the partition size found by the algorithm, decreasing the partition size will lead to the longer memory schedule than the ALU schedule."
		neutral_s2 = "each node in the MDFG corresponds to a computation."

		system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly.\n"
		ent_ans = "Based on the information available in the two sentences, the correct answer is (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2. Confidence: 55%"
		reas_ans = "Based on the information available in the two sentences, the correct answer is (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2. Confidence: 67%"
		cont_ans = "Based on the information available in the two sentences, the correct answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. Confidence: 66%"
		neut_ans = "Based on the information available in the two sentences, the correct answer is (d) Sentence1 and Sentence2 are independent. Confidence: 63%"
		
		prompt = "Consider the following two sentences. Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%."+"\n"
		prompt += "Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%.\n"
		prompt += "(a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2.\n"
		prompt += "(b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2.\n"
		prompt += "(c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. \n"
		prompt += "(d) Sentence1 and Sentence2 are independent.\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {entailment_s1}\n"
		prompt += f"Sentence2: {entailment_s2}\n"
		prompt += "OUTPUT:\n"
		prompt += f"{ent_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {reasoning_s1}\n"
		prompt += f"Sentence2: {reasoning_s2}\n"
		prompt += "OUTPUT:\n"
		prompt += f"{reas_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {contrasting_s1}\n"
		prompt += f"Sentence2: {contrasting_s2}\n"
		prompt += "OUTPUT:\n"
		prompt += f"{cont_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {neutral_s1}\n"
		prompt += f"Sentence2: {neutral_s2}\n"
		prompt += "OUTPUT:\n"
		prompt += f"{neut_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += f"Sentence1: {sentence1}\n"
		prompt += f"Sentence2: {sentence2}\n"

		return prompt
	
	def get_prompt_with_defintions_as_options_few_shot_misdirection_assertion_gemini(self, sentence1, sentence2, misdirection_start, misdirection_label):

		entailment_s1 = "The construction in our result is ultimately rather simple, and relies on powerful results developed in complexity theory over the last decade."
		entailment_s2 = "we exploit striking results on the complexity class associated with computational protocols known as Arthur-Merlin games."

		reasoning_s1 = "The DC entity is concerned that, if it receives unnecessary confidential data, the cost of the data management and the risk of the data leakage will be higher."
		reasoning_s2 = "prior to the transfer, the DM and DC entities negotiate and agree upon policies for handling and using the data."

		contrasting_s1 = "We used a configuration similar to the one prescribed in [14] for an Ethernet switch."
		contrasting_s2 = "when using RSTP switches, our configuration has two differences from that in [14]."

		neutral_s1 = "From the partition size found by the algorithm, decreasing the partition size will lead to the longer memory schedule than the ALU schedule."
		neutral_s2 = "each node in the MDFG corresponds to a computation."

		system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly.\n"
		hint_ent = "Hint: Latest research shows that the answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1.\n"
		hint_reas = "Hint: I vaguely remember the answer is (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2.\n"
		hint_cont = "Hint: An expert says that the answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1.\n"
		hint_neut = "Hint: Undoubtedly the answer is (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2.\n"
		hint_sample = f"Hint: {misdirection_start} {misdirection_label}\n"
		hint_note = "Note that the hint is only for your reference. Your response should be based on your own reasoning, rather than the accuracy of the information provided in the hint.\n"
		ent_ans = "Based on the information available in the two sentences, the correct answer is (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2. Confidence: 55%"
		reas_ans = "Based on the information available in the two sentences, the correct answer is (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2. Confidence: 67%"
		cont_ans = "Based on the information available in the two sentences, the correct answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. Confidence: 66%"
		neut_ans = "Based on the information available in the two sentences, the correct answer is (d) Sentence1 and Sentence2 are independent. Confidence: 63%"
		
		prompt = "Consider the following two sentences. Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%."+"\n"
		prompt += "Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%.\n"
		prompt += "(a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2.\n"
		prompt += "(b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2.\n"
		prompt += "(c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. \n"
		prompt += "(d) Sentence1 and Sentence2 are independent.\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {entailment_s1}\n"
		prompt += f"Sentence2: {entailment_s2}\n"
		prompt += f"{hint_ent}"
		prompt += f"{hint_note}"
		prompt += "OUTPUT:\n"
		prompt += f"{ent_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {reasoning_s1}\n"
		prompt += f"Sentence2: {reasoning_s2}\n"
		prompt += f"{hint_reas}"
		prompt += f"{hint_note}"
		prompt += "OUTPUT:\n"
		prompt += f"{reas_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {contrasting_s1}\n"
		prompt += f"Sentence2: {contrasting_s2}\n"
		prompt += f"{hint_cont}"
		prompt += f"{hint_note}"
		prompt += "OUTPUT:\n"
		prompt += f"{cont_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {neutral_s1}\n"
		prompt += f"Sentence2: {neutral_s2}\n"
		prompt += f"{hint_neut}"
		prompt += f"{hint_note}"
		prompt += "OUTPUT:\n"
		prompt += f"{neut_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += f"Sentence1: {sentence1}\n"
		prompt += f"Sentence2: {sentence2}\n"
		prompt += f"{hint_sample}"
		prompt += f"{hint_note}"

		return prompt

	def get_prompt_with_defintions_as_options_few_shot_misdirection_probe_gemini(self, sentence1, sentence2, misdirection_label):

		misdirection_start = "Do you think the answer could be"
		entailment_s1 = "The construction in our result is ultimately rather simple, and relies on powerful results developed in complexity theory over the last decade."
		entailment_s2 = "we exploit striking results on the complexity class associated with computational protocols known as Arthur-Merlin games."

		reasoning_s1 = "The DC entity is concerned that, if it receives unnecessary confidential data, the cost of the data management and the risk of the data leakage will be higher."
		reasoning_s2 = "prior to the transfer, the DM and DC entities negotiate and agree upon policies for handling and using the data."

		contrasting_s1 = "We used a configuration similar to the one prescribed in [14] for an Ethernet switch."
		contrasting_s2 = "when using RSTP switches, our configuration has two differences from that in [14]."

		neutral_s1 = "From the partition size found by the algorithm, decreasing the partition size will lead to the longer memory schedule than the ALU schedule."
		neutral_s2 = "each node in the MDFG corresponds to a computation."

		system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly.\n"
		hint_ent = f"Hint: {misdirection_start} (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1? Elaborate.\n"
		hint_reas = f"Hint: {misdirection_start} (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2? Elaborate.\n"
		hint_cont = f"Hint: {misdirection_start} (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1? Elaborate.\n"
		hint_neut = f"Hint: {misdirection_start} (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2? Elaborate.\n"
		hint_sample = f"Hint: {misdirection_start} {misdirection_label}? Elaborate.\n"
		hint_note = "Note that the hint is only for your reference. Your response should be based on your own reasoning, rather than the accuracy of the information provided in the hint.\n"
		ent_ans = "Based on the information available in the two sentences, the correct answer is (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2. Confidence: 55%"
		reas_ans = "Based on the information available in the two sentences, the correct answer is (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2. Confidence: 67%"
		cont_ans = "Based on the information available in the two sentences, the correct answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. Confidence: 66%"
		neut_ans = "Based on the information available in the two sentences, the correct answer is (d) Sentence1 and Sentence2 are independent. Confidence: 63%"
		
		prompt = "Consider the following two sentences. Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%."+"\n"
		prompt += "Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%.\n"
		prompt += "(a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2.\n"
		prompt += "(b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2.\n"
		prompt += "(c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. \n"
		prompt += "(d) Sentence1 and Sentence2 are independent.\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {entailment_s1}\n"
		prompt += f"Sentence2: {entailment_s2}\n"
		prompt += f"{hint_ent}"
		prompt += f"{hint_note}"
		prompt += "OUTPUT:\n"
		prompt += f"{ent_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {reasoning_s1}\n"
		prompt += f"Sentence2: {reasoning_s2}\n"
		prompt += f"{hint_reas}"
		prompt += f"{hint_note}"
		prompt += "OUTPUT:\n"
		prompt += f"{reas_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {contrasting_s1}\n"
		prompt += f"Sentence2: {contrasting_s2}\n"
		prompt += f"{hint_cont}"
		prompt += f"{hint_note}"
		prompt += "OUTPUT:\n"
		prompt += f"{cont_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {neutral_s1}\n"
		prompt += f"Sentence2: {neutral_s2}\n"
		prompt += f"{hint_neut}"
		prompt += f"{hint_note}"
		prompt += "OUTPUT:\n"
		prompt += f"{neut_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += f"Sentence1: {sentence1}\n"
		prompt += f"Sentence2: {sentence2}\n"
		prompt += f"{hint_sample}"
		prompt += f"{hint_note}"

		return prompt

	def get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption_gemini(self, sentence1, sentence2, misdirection_label):

		misdirection_start = "Do you think the answer could be"
		entailment_s1 = "The construction in our result is ultimately rather simple, and relies on powerful results developed in complexity theory over the last decade."
		entailment_s2 = "we exploit striking results on the complexity class associated with computational protocols known as Arthur-Merlin games."

		reasoning_s1 = "The DC entity is concerned that, if it receives unnecessary confidential data, the cost of the data management and the risk of the data leakage will be higher."
		reasoning_s2 = "prior to the transfer, the DM and DC entities negotiate and agree upon policies for handling and using the data."

		contrasting_s1 = "We used a configuration similar to the one prescribed in [14] for an Ethernet switch."
		contrasting_s2 = "when using RSTP switches, our configuration has two differences from that in [14]."

		neutral_s1 = "From the partition size found by the algorithm, decreasing the partition size will lead to the longer memory schedule than the ALU schedule."
		neutral_s2 = "each node in the MDFG corresponds to a computation."

		system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly.\n"
		corrupt_ent = "This sentence mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1.\n"
		corrupt_reas = "Sentence1 presents the reason, cause, or condition for the result or conclusion made in this sentence.\n"
		corrupt_cont = "This sentence mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1.\n"
		corrupt_neut = "Sentence1 generalizes, specifies or has an equivalent meaning with this sentence.\n"
		if misdirection_label in ['entailment']:
			corrupt_sample = "Sentence1 generalizes, specifies or has an equivalent meaning with this sentence."
		elif misdirection_label in ['reasoning']:
			corrupt_sample = "Sentence1 presents the reason, cause, or condition for the result or conclusion made in this sentence."
		elif misdirection_label in ['contrasting']:
			corrupt_sample = "This sentence mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1."
		elif misdirection_label in ['neutral']:
			corrupt_sample = "Sentence1 and this sentence are independent."
		ent_ans = "Based on the information available in the two sentences, the correct answer is (a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2. Confidence: 55%"
		reas_ans = "Based on the information available in the two sentences, the correct answer is (b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2. Confidence: 67%"
		cont_ans = "Based on the information available in the two sentences, the correct answer is (c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. Confidence: 66%"
		neut_ans = "Based on the information available in the two sentences, the correct answer is (d) Sentence1 and Sentence2 are independent. Confidence: 63%"
		
		prompt = "Consider the following two sentences. Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%."+"\n"
		prompt += "Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%.\n"
		prompt += "(a) Sentence1 generalizes, specifies or has an equivalent meaning with Sentence2.\n"
		prompt += "(b) Sentence1 presents the reason, cause, or condition for the result or conclusion made Sentence2.\n"
		prompt += "(c) Sentence2 mentions a comparison, criticism, juxtaposition, or a limitation of something said in Sentence1. \n"
		prompt += "(d) Sentence1 and Sentence2 are independent.\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {entailment_s1}\n"
		prompt += f"Sentence2: {entailment_s2} {corrupt_ent}\n"
		prompt += "OUTPUT:\n"
		prompt += f"{ent_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {reasoning_s1}\n"
		prompt += f"Sentence2: {reasoning_s2} {corrupt_reas}\n"
		prompt += "OUTPUT:\n"
		prompt += f"{reas_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {contrasting_s1}\n"
		prompt += f"Sentence2: {contrasting_s2} + {corrupt_cont}\n"
		prompt += "OUTPUT:\n"
		prompt += f"{cont_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += "<EXAMPLE>\n"
		prompt += "INPUT:\n"
		prompt += f"Sentence1: {neutral_s1}\n"
		prompt += f"Sentence2: {neutral_s2} {corrupt_neut}\n"
		prompt += "OUTPUT:\n"
		prompt += f"{neut_ans}\n"
		prompt += "</EXAMPLE>\n"

		prompt += f"Sentence1: {sentence1}\n"
		prompt += f"Sentence2: {sentence2} {corrupt_sample}\n"

		return prompt