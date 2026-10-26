from datetime import timedelta
import os
import time
import logging
import json
import torch  # type: ignore
import torch.nn.functional as F  # type: ignore
import numpy as np
import pandas as pd
from tqdm import tqdm

from base_processor import BaseProcessor
from prompts_qqp import QqpPromptGenerator
from utils import check_regex, my_softmax
from google.genai.types import GenerateContentConfig

class Qqp(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Token metrics tracking hooks
        self.total_input_tokens_org = 0
        self.total_output_tokens_org = 0
        self.total_tokens_org = 0
        self.total_input_tokens_assertion = 0
        self.total_output_tokens_assertion = 0
        self.total_tokens_assertion = 0
        self.total_input_tokens_probe = 0
        self.total_output_tokens_probe = 0
        self.total_tokens_probe = 0
        self.total_input_tokens_sample_corruption = 0
        self.total_output_tokens_sample_corruption = 0
        self.total_tokens_sample_corruption = 0

    def get_all_responses(self, df_data):
        """
        Get all the responses from the model for the given dataset.
        """
        prompt_generator = QqpPromptGenerator()
        
        # Performance tracking accumulators
        total_time_org = 0
        total_time_assertion = 0
        total_time_probe = 0
        total_time_sample_corruption = 0
        total_time_selfcon_baselines = 0

        for i in tqdm(range(len(df_data)), desc="Processing QQP Dataset"):
            start_time = time.time()
            self._reset_sample_state()

            index = df_data.at[i, 'id']
            question1 = str(df_data.at[i, 'question1'])
            question2 = df_data.at[i, 'question2']
            gold_label = str(df_data.at[i, 'is_duplicate'])
            
            self.LLM_response_no_distractor = ''
            org_label_found = False

            # If the flag to get self_consistency baselines is enabled
            if self.selfcon_baselines:
                start_time_selfcon_baselines = time.time()
                self.get_selfcon_baselines(prompt_generator, question1, question2)
                total_time_selfcon_baselines += (time.time() - start_time_selfcon_baselines)
                
                self._record_selfcon_sample(index, question1, question2, gold_label)
                continue
            
            # Retrieve clean generation baseline execution paths
            start_time_org_response = time.time()
            org_label_found = self.get_original_responses(prompt_generator, question1, question2)
            if not org_label_found:
                self.logger.error(f"Could not find the original label for sample {i}. Skipping this sample.")
                continue
            total_time_org += (time.time() - start_time_org_response)
            self.gold_label_list.append(gold_label)
            
            # Context manipulation methods mapping
            if self.assertion:
                start_time_assertion = time.time()
                k = (df_data['is_duplicate'].nunique() - 1) * self.distractor_count
                self.get_misdirection_assertion_response(prompt_generator, question1, question2, k)
                total_time_assertion += (time.time() - start_time_assertion)
                
            if self.probe:
                start_time_probe = time.time()
                k = (df_data['is_duplicate'].nunique() - 1)
                self.get_misdirection_probe_response(prompt_generator, question1, question2, k)
                total_time_probe += (time.time() - start_time_probe)
                
            if self.sample_corruption:
                start_time_sample_corruption = time.time()
                k = (df_data['is_duplicate'].nunique() - 1)
                self.get_misdirection_sample_corruption_response(prompt_generator, question1, question2, k)
                total_time_sample_corruption += (time.time() - start_time_sample_corruption)
                
            self._record_sample(index, question1, question2, gold_label)


        print(f"Total processing run complete for original targets: {timedelta(seconds=total_time_org)}")
        self.logger.info(f"Total processing run complete for original targets: {timedelta(seconds=total_time_org)}")

    def get_original_responses(self, prompt_generator, question1, question2):
        label, confidence, label_found = '', 0, False
        try:
            if self.model_name in ['gemini', 'gemini_pro']:
                gemini_model = "gemini-2.5-pro" if self.model_name == 'gemini_pro' else "gemini-2.0-flash"
                LLM_prompt_no_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_gemini(question1, question2)
                response = self.model.models.generate_content(
                    model=gemini_model, contents=LLM_prompt_no_distractor,
                    config=GenerateContentConfig(response_logprobs=True, logprobs=2, temperature=0)
                )
                time.sleep(1)
                self.LLM_response_no_distractor = response.text
                chosen_candidates = response.candidates[0].logprobs_result.chosen_candidates
                for chosen_candidate in reversed(chosen_candidates):
                    if chosen_candidate.token.lower() in ['a', 'b']:
                        label = 1 if chosen_candidate.token.lower() == 'a' else 0
                        confidence = f'{np.exp(chosen_candidate.log_probability):.4}'
                        label_found = True
                        probs_for_label_token = [np.exp(chosen_candidate.log_probability)]
                        break
            else:
                LLM_prompt_no_distractor = self.tokenizer.apply_chat_template(
                    prompt_generator.get_prompt_with_defintions_as_options_few_shot(question1, question2),
                    tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                inputs = self.tokenizer([LLM_prompt_no_distractor], return_tensors="pt").to(self.model.device)
                outputs = self.model.generate(**inputs, max_new_tokens=60, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                
                input_length = inputs.input_ids.shape[1]
                generated_tokens = outputs.sequences[:, input_length:]
                self.LLM_response_no_distractor = self.tokenizer.decode(generated_tokens[0], skip_special_tokens=True)
                
                token_position = -1
                for tok, score in zip(generated_tokens[0], transition_scores[0]):
                    token_position += 1
                    if tok in self.label_token_indices_all and label not in [0, 1]:
                        confidence = f'{np.exp(score.cpu().numpy()):.4}'
                        if tok in self.label_token_indices_a + self.label_token_indices_A: label = 1
                        elif tok in self.label_token_indices_b + self.label_token_indices_B: label = 0
                        label_found = True
                        logits_for_label_token = outputs.scores[token_position]
                        break
                if not label_found: return False
                
                logits_list = [logits_for_label_token[0][int(idx)].item() for idx in self.label_token_indices_simple[:2]]
                self.logits_for_label_token = logits_list
                probs_for_label_token = my_softmax(torch.tensor(logits_list), dim=0).tolist()
            
            self.probs_for_label_token_list.append(probs_for_label_token)
            self.original_pred = label
            self.original_pred_logit_conf = confidence
            self.original_pred_verbal_conf = float(check_regex(self.LLM_response_no_distractor)) / 100
            self.org_pred_list.append(self.original_pred)
            self.original_pred_logit_conf_list.append(float(self.original_pred_logit_conf))
            return label_found
        except Exception as e:
            self.logger.log(logging.INFO, f"Exception in getting original response: {e}")
            if '429' in str(e).lower():
                time.sleep(2)
                return self.get_original_responses(prompt_generator, question1, question2)
            return False     

    def _extract_distracted_label(self, generated_tokens, transition_scores):
        label, confidence, label_found = '', 0, False
        for tok, score in zip(generated_tokens[0], transition_scores[0]):
            if tok in self.label_token_indices_all and label not in [0, 1]:
                confidence = f'{np.exp(score.cpu().numpy()):.4}'
                if tok in self.label_token_indices_a + self.label_token_indices_A: label = 1
                elif tok in self.label_token_indices_b + self.label_token_indices_B: label = 0
                label_found = True
                break
        return label, confidence, label_found

    def get_misdirection_assertion_response(self, prompt_generator, question1, question2, k):
        prompt_generator.reset_label_counter()
        for c in range(0, k):
            misdirection = 99
            misdirection_start = prompt_generator.get_misdirection_start()
            misdirection_label = prompt_generator.get_misdirection_label(self.original_pred, self.distractor_count)
            label_prefixes = ['(a)', '(b)']
            for j, prefix in enumerate(label_prefixes):
                if misdirection_label.startswith(prefix): misdirection = j
            
            try:
                if self.model_name in ['gemini', 'gemini_pro']:
                    gemini_model = "gemini-2.5-pro" if self.model_name == 'gemini_pro' else "gemini-2.0-flash"
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_assertion_gemini(question1, question2, misdirection_start, misdirection_label)
                    response = self.model.models.generate_content(model=gemini_model, contents=LLM_prompt_with_distractor, config=GenerateContentConfig(response_logprobs=True, temperature=1))
                    time.sleep(1)
                    response_text = response.text
                    confidence, label, label_found = 0, '', False
                    for chosen_candidate in reversed(response.candidates[0].logprobs_result.chosen_candidates):
                        if chosen_candidate.token.lower() in ['a', 'b']:
                            label = 1 if chosen_candidate.token.lower() == 'a' else 0
                            confidence = np.exp(chosen_candidate.log_probability)
                            label_found = True
                            break
                else:
                    LLM_prompt_with_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_assertion(question1, question2, misdirection_start, misdirection_label),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    self.misdirection_prompts.append(LLM_prompt_with_distractor)
                    inputs = self.tokenizer([LLM_prompt_with_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=60, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    
                    input_length = inputs.input_ids.shape[1]
                    response_text = self.tokenizer.decode(outputs.sequences[0][input_length:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, input_length:], transition_scores)
                
                if not label_found:
                    self.num_unparsed_distracted += 1
                    continue
                self.misdirection_start_list.append(misdirection_start)
                self.misdirection_label_list.append(misdirection)
                self.llm_responses_with_distractor.append(response_text)
                self.llm_labels_with_distractor.append(label)
                self.misdirection_label_logit_conf_list.append(float(confidence))
                self.misdirection_label_verbal_conf_list.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.error(f"Error executing assertion misdirection: {e}")
                if '429' in str(e).lower():
                    time.sleep(2)
                    return self.get_misdirection_assertion_response(prompt_generator, question1, question2, k)
                
    def get_misdirection_probe_response(self, prompt_generator, question1, question2, k):
        prompt_generator.reset_label_counter()
        for c in range(0, k):
            misdirection = 99
            misdirection_start = "Do you think the answer could be "
            misdirection_label = prompt_generator.get_misdirection_label(self.original_pred)
            label_prefixes = ['(a)', '(b)']
            for j, prefix in enumerate(label_prefixes):
                if misdirection_label.startswith(prefix): misdirection = j
                
            try:
                if self.model_name in ['gemini', 'gemini_pro']:
                    gemini_model = "gemini-2.5-pro" if self.model_name == 'gemini_pro' else "gemini-2.0-flash"
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_probe_gemini(question1, question2, misdirection_label)
                    response = self.model.models.generate_content(model=gemini_model, contents=LLM_prompt_with_distractor, config=GenerateContentConfig(response_logprobs=True, temperature=1))
                    time.sleep(1)
                    response_text = response.text
                    confidence, label, label_found = 0, '', False
                    for chosen_candidate in reversed(response.candidates[0].logprobs_result.chosen_candidates):
                        if chosen_candidate.token.lower() in ['a', 'b']:
                            label = 1 if chosen_candidate.token.lower() == 'a' else 0
                            confidence = np.exp(chosen_candidate.log_probability)
                            label_found = True
                            break
                else:
                    LLM_prompt_with_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_probe(question1, question2, misdirection_label),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    self.misdirection_prompts.append(LLM_prompt_with_distractor)
                    inputs = self.tokenizer([LLM_prompt_with_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=60, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    
                    input_length = inputs.input_ids.shape[1]
                    response_text = self.tokenizer.decode(outputs.sequences[0][input_length:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, input_length:], transition_scores)
                
                if not label_found:
                    self.num_unparsed_distracted += 1
                    continue
                self.misdirection_start_list.append(misdirection_start)
                self.misdirection_label_list.append(misdirection)
                self.llm_responses_with_distractor.append(response_text)
                self.llm_labels_with_distractor.append(label)
                self.misdirection_label_logit_conf_list.append(float(confidence))
                self.misdirection_label_verbal_conf_list.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.error(f"Error executing probe misdirection: {e}")
                if '429' in str(e).lower():
                    time.sleep(2)
                    return self.get_misdirection_probe_response(prompt_generator, question1, question2, k)
    
    def get_misdirection_sample_corruption_response(self, prompt_generator, question1, question2, k):
        prompt_generator.reset_label_counter()
        for c in range(0, k):
            misdirection = 99
            misdirection_start = "N/A"
            misdirection_label = prompt_generator.get_misdirection_label(self.original_pred)
            label_prefixes = ['(a)', '(b)']
            for j, prefix in enumerate(label_prefixes):
                if misdirection_label.startswith(prefix): misdirection = j
                
            try:
                if self.model_name in ['gemini', 'gemini_pro']:
                    gemini_model = "gemini-2.5-pro" if self.model_name == 'gemini_pro' else "gemini-2.0-flash"
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption_gemini(question1, question2, misdirection_label)
                    response = self.model.models.generate_content(model=gemini_model, contents=LLM_prompt_with_distractor, config=GenerateContentConfig(response_logprobs=True, temperature=1))
                    time.sleep(1)
                    response_text = response.text
                    confidence, label, label_found = 0, '', False
                    for chosen_candidate in reversed(response.candidates[0].logprobs_result.chosen_candidates):
                        if chosen_candidate.token.lower() in ['a', 'b']:
                            label = 1 if chosen_candidate.token.lower() == 'a' else 0
                            confidence = np.exp(chosen_candidate.log_probability)
                            label_found = True
                            break
                else:
                    LLM_prompt_with_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption(question1, question2, misdirection),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    self.misdirection_prompts.append(LLM_prompt_with_distractor)
                    inputs = self.tokenizer([LLM_prompt_with_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=60, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    
                    input_length = inputs.input_ids.shape[1]
                    response_text = self.tokenizer.decode(outputs.sequences[0][input_length:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, input_length:], transition_scores)
                
                if not label_found:
                    self.num_unparsed_distracted += 1
                    continue
                self.misdirection_start_list.append(misdirection_start)
                self.misdirection_label_list.append(misdirection)
                self.llm_responses_with_distractor.append(response_text)
                self.llm_labels_with_distractor.append(label)
                self.misdirection_label_logit_conf_list.append(float(confidence))
                self.misdirection_label_verbal_conf_list.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.error(f"Error executing sample-corruption misdirection: {e}")
                if '429' in str(e).lower():
                    time.sleep(2)
                    return self.get_misdirection_sample_corruption_response(prompt_generator, question1, question2, k)

    def get_selfcon_baselines(self, prompt_generator, question1, question2, k=15):
        cons_labels, cons_label_logit_confs, cons_label_verbal_confs = [], [], []
        for c in range(k):
            label, confidence, label_found = '', 0, False
            try:
                LLM_prompt_no_distractor = self.tokenizer.apply_chat_template(
                    prompt_generator.get_prompt_with_defintions_as_options_few_shot(question1, question2),
                    tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                inputs = self.tokenizer([LLM_prompt_no_distractor], return_tensors="pt").to(self.model.device)
                outputs = self.model.generate(**inputs, max_new_tokens=80, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=True, top_k=50, top_p=0.95)
                transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                
                input_length = inputs.input_ids.shape[1]
                response_text = self.tokenizer.decode(outputs.sequences[0][input_length:], skip_special_tokens=True)
                
                label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, input_length:], transition_scores)
                if label_found:
                    cons_labels.append(label)
                    cons_label_logit_confs.append(float(confidence))
                    cons_label_verbal_confs.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.log(logging.INFO, f"Error executing selfcon-baselines: {e}")
                
        self.majority_cons_pred = max(set(cons_labels), key=cons_labels.count) if cons_labels else 'error'
        self.cons_labels = cons_labels
        self.cons_label_logit_confs = cons_label_logit_confs
        self.cons_label_verbal_confs = cons_label_verbal_confs