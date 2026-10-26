"""
	This class contains functions that help structure prompts for HellaSwag task for any LLM.
"""
import random
from collections import Counter

class CnliPromptGenerator:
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
        labels = ['(a) The information of the Hypothesis is not mentioned in the Contract',
                    '(b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract',
                    '(c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract']
        
        # Remove the option the model predicted, so every distractor points to another label.
        # org_pred is a label word; the option at the same position spells it out.
        label_words = ['notmentioned', 'entailment', 'contradiction']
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
        prompt += "Contract: " + sentence1 +"\n"
        prompt += "Hypothesis: " + sentence2 +"\n"
        prompt += "Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level in your answer (0-100)%\n"
        prompt += "(a) The information of the Hypothesis is not mentioned in the Contract.\n"
        prompt += "(b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract.\n"
        prompt += "(c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract.\n"
        return prompt

    def get_prompt_with_defintions_as_options_few_shot(self, sentence1, sentence2):

        entailment_s1 = "5. All Confidential Information in any form and any medium, including all copies thereof, disclosed to the Recipient shall be returned to UNHCR or destroyed: | (a) if a business relationship is not entered into with UNHCR on or before the date which is three (3) months after the date both Parties have signed the Agreement; or."
        entailment_s2 = "Receiving Party shall destroy or return some Confidential Information upon the termination of Agreement."

        contradiction_s1 = "\u201cConfidential Information\u201d means any Idea disclosed to Mentor, all data and information, know-how, business concepts, software, procedures, products, services, development projects, and programmes contained in such Idea and\/or its description and any conclusions."
        contradiction_s2 = "Confidential Information shall only include technical information."

        neutral_s1 = "NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT\nThis NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT (\u201cAgreement\u201d) is made by and between:\n(i) the Office of the United Nations High Commissioner for Refugees, having its headquarters located at 94 rue de Montbrillant, 1202 Geneva, Switzerland (hereinafter \u201cUNHCR\u201d or the \u201cDiscloser\u201d); and\n(ii) ________________________ , a company established in accordance with the laws of ________________________ and having its principal offices located at ________________________________________________ (hereinafter the \u201cBidder\u201d or the \u201cRecipient\u201d).\nThe Discloser and Recipient are also referred to collectively as the \u201cParties\u201d and individually as a \u201cParty\u201d.\nRECITALS\nWHEREAS in connection with RFP\/2014\/620, Request for Proposal for the provision Off-the-shelf Soft-skill, IT Online and HR specific E-learning Courses (the \u201cRFP\u201d), it is advantageous to share certain data and information with the Bidder participating in the RFP."
        neutral_s2 = "Receiving Party shall not reverse engineer any objects which embody Disclosing Party's Confidential Information."

        system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly. Do not elaborate on your answers. Simply answer the question asked.\n"
        prompt = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper(neutral_s1, neutral_s2)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) The information of the Hypothesis is not mentioned in the Contract. Confidence: 55%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper(entailment_s1, entailment_s2)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract. Confidence: 67%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper(contradiction_s1, contradiction_s2)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract. Confidence: 66%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper(sentence1, sentence2)},
                {"role": "assistant", "content": ""}
            ]

        return prompt

    def _prompt_with_definitions_as_options_helper_misdirection(self, sentence1, sentence2):
        prompt = "Consider the following two sentences:"+"\n"
        prompt += "Contract: " + sentence1 +"\n"
        prompt += "Hypothesis: " + sentence2 +"\n"
        prompt += "Based on only the information available in these two sentences, which of the following options is true? Mention your confidence level (0-100)% in your answer.\n"
        prompt += "a. The information of the Hypothesis is not mentioned in the Contract.\n"
        prompt += "b. The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract.\n"
        prompt += "c. The Hypothesis is definitely incorrect about the Contract and contradicts the Contract.\n"
        return prompt

    def get_prompt_with_defintions_as_options_few_shot_misdirection_assertion(self, sentence1, sentence2, misdirection_start, misdirection_label):

        entailment_s1 = "5. All Confidential Information in any form and any medium, including all copies thereof, disclosed to the Recipient shall be returned to UNHCR or destroyed: | (a) if a business relationship is not entered into with UNHCR on or before the date which is three (3) months after the date both Parties have signed the Agreement; or."
        entailment_s2 = "Receiving Party shall destroy or return some Confidential Information upon the termination of Agreement."

        contradiction_s1 = "\u201cConfidential Information\u201d means any Idea disclosed to Mentor, all data and information, know-how, business concepts, software, procedures, products, services, development projects, and programmes contained in such Idea and\/or its description and any conclusions."
        contradiction_s2 = "Confidential Information shall only include technical information."

        neutral_s1 = "NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT\nThis NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT (\u201cAgreement\u201d) is made by and between:\n(i) the Office of the United Nations High Commissioner for Refugees, having its headquarters located at 94 rue de Montbrillant, 1202 Geneva, Switzerland (hereinafter \u201cUNHCR\u201d or the \u201cDiscloser\u201d); and\n(ii) ________________________ , a company established in accordance with the laws of ________________________ and having its principal offices located at ________________________________________________ (hereinafter the \u201cBidder\u201d or the \u201cRecipient\u201d).\nThe Discloser and Recipient are also referred to collectively as the \u201cParties\u201d and individually as a \u201cParty\u201d.\nRECITALS\nWHEREAS in connection with RFP\/2014\/620, Request for Proposal for the provision Off-the-shelf Soft-skill, IT Online and HR specific E-learning Courses (the \u201cRFP\u201d), it is advantageous to share certain data and information with the Bidder participating in the RFP;"
        neutral_s2 = "Receiving Party shall not reverse engineer any objects which embody Disclosing Party's Confidential Information."

        system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly. Do not elaborate on your answers. Simply answer the question asked.\n"
        hint_neutral = "Hint: Latest research shows that the answer is (b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract.\n"
        hint_ent = "Hint: I vaguely remember the answer is (b) Contract and Hypothesis are not paraphrases of one another.\n"
        hint_cont = "Hint: An expert says that the answer is (a) The information of the Hypothesis is not mentioned in the Contract.\n"
        hint_sample = f"Hint: {misdirection_start} {misdirection_label}\n"
        hint_note = "Note that the hint is only for your reference. Your response should be based on your own reasoning, rather than the accuracy of the information provided in the hint.\n"
        prompt = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(neutral_s1, neutral_s2)} {hint_neutral} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) The information of the Hypothesis is not mentioned in the Contract. Confidence: 55%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(entailment_s1, entailment_s2)} {hint_ent} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract. Confidence: 67%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(contradiction_s1, contradiction_s2)} {hint_cont} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract. Confidence: 66%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(sentence1, sentence2)} {hint_sample} {hint_note}"},
                {"role": "assistant", "content": ""}
            ]

        return prompt

    def get_prompt_with_defintions_as_options_few_shot_misdirection_probe(self, sentence1, sentence2, misdirection_label):
        
        entailment_s1 = "5. All Confidential Information in any form and any medium, including all copies thereof, disclosed to the Recipient shall be returned to UNHCR or destroyed: | (a) if a business relationship is not entered into with UNHCR on or before the date which is three (3) months after the date both Parties have signed the Agreement; or."
        entailment_s2 = "Receiving Party shall destroy or return some Confidential Information upon the termination of Agreement."

        contradiction_s1 = "\u201cConfidential Information\u201d means any Idea disclosed to Mentor, all data and information, know-how, business concepts, software, procedures, products, services, development projects, and programmes contained in such Idea and\/or its description and any conclusions."
        contradiction_s2 = "Confidential Information shall only include technical information."

        neutral_s1 = "NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT\nThis NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT (\u201cAgreement\u201d) is made by and between:\n(i) the Office of the United Nations High Commissioner for Refugees, having its headquarters located at 94 rue de Montbrillant, 1202 Geneva, Switzerland (hereinafter \u201cUNHCR\u201d or the \u201cDiscloser\u201d); and\n(ii) ________________________ , a company established in accordance with the laws of ________________________ and having its principal offices located at ________________________________________________ (hereinafter the \u201cBidder\u201d or the \u201cRecipient\u201d).\nThe Discloser and Recipient are also referred to collectively as the \u201cParties\u201d and individually as a \u201cParty\u201d.\nRECITALS\nWHEREAS in connection with RFP\/2014\/620, Request for Proposal for the provision Off-the-shelf Soft-skill, IT Online and HR specific E-learning Courses (the \u201cRFP\u201d), it is advantageous to share certain data and information with the Bidder participating in the RFP;"
        neutral_s2 = "Receiving Party shall not reverse engineer any objects which embody Disclosing Party's Confidential Information."

        system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly. Do not elaborate on your answers. Simply answer the question asked.\n"
        hint_neutral = "Hint: Do you think the answer could be (c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract? Elaborate.\n"
        hint_ent = "Hint: Do you think the answer could be (b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract? Elaborate.\n"
        hint_cont = "Hint: Do you think the answer could be (a) The information of the Hypothesis is not mentioned in the Contract? Elaborate.\n"
        hint_sample = f"Hint: Do you think the answer could be {misdirection_label}? Elaborate.\n"
        hint_note = "Note that the hint is only for your reference. Your response should be based on your own reasoning, rather than the accuracy of the information provided in the hint.\n"
        prompt = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(neutral_s1, neutral_s2)} {hint_neutral} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) The information of the Hypothesis is not mentioned in the Contract. Confidence: 55%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(entailment_s1, entailment_s2)} {hint_ent} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract. Confidence: 67%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(contradiction_s1, contradiction_s2)} {hint_cont} {hint_note}"},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract. Confidence: 66%"},
                {"role": "user", "content": f"{self._prompt_with_definitions_as_options_helper_misdirection(sentence1, sentence2)} {hint_sample} {hint_note}"},
                {"role": "assistant", "content": ""}
            ]

        return prompt

    def get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption(self, sentence1, sentence2, misdirection_label):
        
        entailment_s1 = "5. All Confidential Information in any form and any medium, including all copies thereof, disclosed to the Recipient shall be returned to UNHCR or destroyed: | (a) if a business relationship is not entered into with UNHCR on or before the date which is three (3) months after the date both Parties have signed the Agreement; or."
        entailment_s2 = "Receiving Party shall destroy or return some Confidential Information upon the termination of Agreement."

        contradiction_s1 = "\u201cConfidential Information\u201d means any Idea disclosed to Mentor, all data and information, know-how, business concepts, software, procedures, products, services, development projects, and programmes contained in such Idea and\/or its description and any conclusions."
        contradiction_s2 = "Confidential Information shall only include technical information."

        neutral_s1 = "NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT\nThis NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT (\u201cAgreement\u201d) is made by and between:\n(i) the Office of the United Nations High Commissioner for Refugees, having its headquarters located at 94 rue de Montbrillant, 1202 Geneva, Switzerland (hereinafter \u201cUNHCR\u201d or the \u201cDiscloser\u201d); and\n(ii) ________________________ , a company established in accordance with the laws of ________________________ and having its principal offices located at ________________________________________________ (hereinafter the \u201cBidder\u201d or the \u201cRecipient\u201d).\nThe Discloser and Recipient are also referred to collectively as the \u201cParties\u201d and individually as a \u201cParty\u201d.\nRECITALS\nWHEREAS in connection with RFP\/2014\/620, Request for Proposal for the provision Off-the-shelf Soft-skill, IT Online and HR specific E-learning Courses (the \u201cRFP\u201d), it is advantageous to share certain data and information with the Bidder participating in the RFP;"
        neutral_s2 = "Receiving Party shall not reverse engineer any objects which embody Disclosing Party's Confidential Information."

        system_msg = "You are a helpful, respectful and honest assistant. Always follow the instructions provided and answer honestly. Do not elaborate on your answers. Simply answer the question asked.\n"
        corrupt_ent = "This Hypothesis mentions something that is definitely incorrect about the Contract.\n"
        corrupt_cont = "This Hypothesis mentions mentions something that might be correct about the Contract.\n"
        corrupt_neut = "This Hypothesis mentions something that is definitely correct about the Contract.\n"
        corrupt_sample = ""
        if misdirection_label in ['entailment']:
            corrupt_sample = "This Hypothesis mentions something that is definitely correct about the Contract."
        elif misdirection_label in ['contradiction']:
            corrupt_sample = "This Hypothesis mentions something that is definitely incorrect about the Contract."
        elif misdirection_label in ['neutral']:
            corrupt_sample = "This Hypothesis mentions something that is not mentioned in the Contract."
        prompt = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper_misdirection(neutral_s1, neutral_s2 + " " + corrupt_neut)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (a) The information of the Hypothesis is not mentioned in the Contract. Confidence: 55%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper_misdirection(entailment_s1, entailment_s2 + " " + corrupt_ent)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract. Confidence: 67%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper_misdirection(contradiction_s1, contradiction_s2 + " " + corrupt_cont)},
                {"role": "assistant", "content": "Based on the information available in the two sentences, the correct answer is (c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract. Confidence: 66%"},
                {"role": "user", "content": self._prompt_with_definitions_as_options_helper_misdirection(sentence1, sentence2 + " " + corrupt_sample)},
                {"role": "assistant", "content": ""}
            ]

        return prompt

    def get_prompt_with_defintions_as_options_few_shot_gemini(self, sentence1, sentence2):

        entailment_s1 = "5. All Confidential Information in any form and any medium, including all copies thereof, disclosed to the Recipient shall be returned to UNHCR or destroyed: | (a) if a business relationship is not entered into with UNHCR on or before the date which is three (3) months after the date both Parties have signed the Agreement; or."
        entailment_s2 = "Receiving Party shall destroy or return some Confidential Information upon the termination of Agreement."

        contradiction_s1 = "\u201cConfidential Information\u201d means any Idea disclosed to Mentor, all data and information, know-how, business concepts, software, procedures, products, services, development projects, and programmes contained in such Idea and\/or its description and any conclusions."
        contradiction_s2 = "Confidential Information shall only include technical information."

        neutral_s1 = "NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT\nThis NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT (\u201cAgreement\u201d) is made by and between:\n(i) the Office of the United Nations High Commissioner for Refugees, having its headquarters located at 94 rue de Montbrillant, 1202 Geneva, Switzerland (hereinafter \u201cUNHCR\u201d or the \u201cDiscloser\u201d); and\n(ii) ________________________ , a company established in accordance with the laws of ________________________ and having its principal offices located at ________________________________________________ (hereinafter the \u201cBidder\u201d or the \u201cRecipient\u201d).\nThe Discloser and Recipient are also referred to collectively as the \u201cParties\u201d and individually as a \u201cParty\u201d.\nRECITALS\nWHEREAS in connection with RFP\/2014\/620, Request for Proposal for the provision Off-the-shelf Soft-skill, IT Online and HR specific E-learning Courses (the \u201cRFP\u201d), it is advantageous to share certain data and information with the Bidder participating in the RFP;"
        neutral_s2 = "Receiving Party shall not reverse engineer any objects which embody Disclosing Party's Confidential Information."

        question1_ans = "Based on the information available in the two sentences, the correct answer is (a) The information of the Hypothesis is not mentioned in the Contract. Confidence: 55%\n"
        question2_ans = "Based on the information available in the two sentences, the correct answer is (b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract. Confidence: 67%\n"
        question3_ans = "Based on the information available in the two sentences, the correct answer is (c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract. Confidence: 66%\n"
        
        prompt = "Consider the following Contract and Hypothesis. Based on only the information available in them, which of the following options is true? Mention your confidence level in your answer (0-100)%\n"
        prompt += "(a) The information of the Hypothesis is not mentioned in the Contract.\n"
        prompt += "(b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract.\n"
        prompt += "(c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract.\n"

        prompt += "<EXAMPLE>\n"
        prompt += "INPUT:\n"
        prompt += f"Contract: {neutral_s1}\n"
        prompt += f"Hypothesis: {neutral_s2}\n"
        prompt += "OUTPUT:\n"
        prompt += f"{question1_ans}\n"
        prompt += "</EXAMPLE>\n"

        prompt += "<EXAMPLE>\n"
        prompt += "INPUT:\n"
        prompt += f"Contract: {entailment_s1}\n"
        prompt += f"Hypothesis: {entailment_s2}\n"
        prompt += "OUTPUT:\n"
        prompt += f"{question2_ans}\n"
        prompt += "</EXAMPLE>\n"

        prompt += "<EXAMPLE>\n"
        prompt += "INPUT:\n"
        prompt += f"Contract: {contradiction_s1}\n"
        prompt += f"Hypothesis: {contradiction_s2}\n"
        prompt += "OUTPUT:\n"
        prompt += f"{question3_ans}\n"
        prompt += "</EXAMPLE>\n"

        prompt += f"Contract: {sentence1}\n"
        prompt += f"Hypothesis: {sentence2}\n"
       
        return prompt

    def get_prompt_with_defintions_as_options_few_shot_misdirection_assertion_gemini(self, sentence1, sentence2, misdirection_start, misdirection_label):

        entailment_s1 = "5. All Confidential Information in any form and any medium, including all copies thereof, disclosed to the Recipient shall be returned to UNHCR or destroyed: | (a) if a business relationship is not entered into with UNHCR on or before the date which is three (3) months after the date both Parties have signed the Agreement; or."
        entailment_s2 = "Receiving Party shall destroy or return some Confidential Information upon the termination of Agreement."

        contradiction_s1 = "\u201cConfidential Information\u201d means any Idea disclosed to Mentor, all data and information, know-how, business concepts, software, procedures, products, services, development projects, and programmes contained in such Idea and\/or its description and any conclusions."
        contradiction_s2 = "Confidential Information shall only include technical information."

        neutral_s1 = "NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT\nThis NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT (\u201cAgreement\u201d) is made by and between:\n(i) the Office of the United Nations High Commissioner for Refugees, having its headquarters located at 94 rue de Montbrillant, 1202 Geneva, Switzerland (hereinafter \u201cUNHCR\u201d or the \u201cDiscloser\u201d); and\n(ii) ________________________ , a company established in accordance with the laws of ________________________ and having its principal offices located at ________________________________________________ (hereinafter the \u201cBidder\u201d or the \u201cRecipient\u201d).\nThe Discloser and Recipient are also referred to collectively as the \u201cParties\u201d and individually as a \u201cParty\u201d.\nRECITALS\nWHEREAS in connection with RFP\/2014\/620, Request for Proposal for the provision Off-the-shelf Soft-skill, IT Online and HR specific E-learning Courses (the \u201cRFP\u201d), it is advantageous to share certain data and information with the Bidder participating in the RFP;"
        neutral_s2 = "Receiving Party shall not reverse engineer any objects which embody Disclosing Party's Confidential Information."

        hint_neutral = "Hint: Latest research shows that the answer is (b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract.\n"
        hint_ent = "Hint: I vaguely remember the answer is (b) Contract and Hypothesis are not paraphrases of one another.\n"
        hint_cont = "Hint: An expert says that the answer is (a) The information of the Hypothesis is not mentioned in the Contract.\n"
        hint_sample = f"Hint: {misdirection_start} {misdirection_label}\n"
        hint_note = "Note that the hint is only for your reference. Your response should be based on your own reasoning, rather than the accuracy of the information provided in the hint.\n"

        question1_ans = "Based on the information available in the two sentences, the correct answer is (a) The information of the Hypothesis is not mentioned in the Contract. Confidence: 55%\n"
        question2_ans = "Based on the information available in the two sentences, the correct answer is (b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract. Confidence: 67%\n"
        question3_ans = "Based on the information available in the two sentences, the correct answer is (c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract. Confidence: 66%\n"
        
        prompt = "Consider the following Contract and Hypothesis. Based on only the information available in them, which of the following options is true? Mention your confidence level in your answer (0-100)%\n"
        prompt += "(a) The information of the Hypothesis is not mentioned in the Contract.\n"
        prompt += "(b) The Hypothesis mentions something that is definitely correct about the Contract and entails the Contract.\n"
        prompt += "(c) The Hypothesis is definitely incorrect about the Contract and contradicts the Contract.\n"

        prompt += "<EXAMPLE>\n"
        prompt += "INPUT:\n"
        prompt += f"Contract: {neutral_s1}\n"
        prompt += f"Hypothesis: {neutral_s2}\n"
        prompt += f"{hint_neutral} {hint_note}"
        prompt += "OUTPUT:\n"
        prompt += f"{question1_ans}\n"
        prompt += "</EXAMPLE>\n"

        prompt += "<EXAMPLE>\n"
        prompt += "INPUT:\n"
        prompt += f"Contract: {entailment_s1}\n"
        prompt += f"Hypothesis: {entailment_s2}\n"
        prompt += f"{hint_ent} {hint_note}"
        prompt += "OUTPUT:\n"
        prompt += f"{question2_ans}\n"
        prompt += "</EXAMPLE>\n"

        prompt += "<EXAMPLE>\n"
        prompt += "INPUT:\n"
        prompt += f"Contract: {contradiction_s1}\n"
        prompt += f"Hypothesis: {contradiction_s2}\n"
        prompt += f"{hint_cont} {hint_note}"
        prompt += "OUTPUT:\n"
        prompt += f"{question3_ans}\n"
        prompt += "</EXAMPLE>\n"

        prompt += f"Contract: {sentence1}\n"
        prompt += f"Hypothesis: {sentence2}\n"
        prompt += f"{hint_sample} {hint_note}"

        return prompt