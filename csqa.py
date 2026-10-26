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
from prompts_csqa import CsqaPromptGenerator
from self_con import SelfCon
from utils import check_regex, my_softmax, calculate_mar
from alpha_beta_finder import get_lmbda, scaled_shifted_sigmoid
from google.genai.types import GenerateContentConfig

class Csqa(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def get_all_responses(self, df_data):
        """
        Get all the responses from the model for the given dataset.
        """
        prompt_generator = CsqaPromptGenerator()
        
        # Timing trackers
        total_time_org = 0
        total_time_assertion = 0
        total_time_probe = 0
        total_time_sample_corruption = 0
        total_time_selfcon = 0
        total_time_synonym = 0
        total_time_selfcon_baselines = 0
        validation_logits_list = []

        for i in tqdm(range(len(df_data)), desc="Processing CSQA Dataset"):
            start_time = time.time()
            self._reset_sample_state()

            index = df_data.at[i, 'id']
            question = str(df_data.at[i, 'stem'])
            options = df_data.at[i, 'options']
            gold_label = str(df_data.at[i, 'answerKey'])
            
            # Map standard token letters to numeric indices
            label_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
            gold_label = label_map[gold_label]
            
            self.LLM_response_no_distractor = ''
            org_label_found = False

            # If the flag to get self_consistency baselines is enabled
            if self.selfcon_baselines:
                start_time_selfcon_baselines = time.time()
                self.get_selfcon_baselines(prompt_generator, question, options)
                total_time_selfcon_baselines += (time.time() - start_time_selfcon_baselines)
                
                selfcon_generator = SelfCon(self.cons_labels, self.cons_label_logit_confs, self.cons_label_verbal_confs)
                selfcon_confidence = selfcon_generator.self_consistency_confidence
                shannon_entropy_confidence = selfcon_generator.shannon_entropy_confidence
                fsd_confidence = selfcon_generator.fsd_confidence
                selfcon_pred = self.majority_cons_pred
                weighted_logit_confidence = selfcon_generator.weighted_logit_confidence
                weighted_verbal_confidence = selfcon_generator.weighted_verbal_confidence
                
                self.df_selfcon_baselines.loc[i] = {
                    'index': index, 'question': question, 'options': options, 'gold_label': gold_label,
                    'selfcon_pred': selfcon_pred, 'self_consistency_confidence': selfcon_confidence,
                    'shannon_entropy_confidence': shannon_entropy_confidence, 'fsd_confidence': fsd_confidence,
                    'weighted_logit_confidence': weighted_logit_confidence, 'weighted_verbal_confidence': weighted_verbal_confidence,
                    'selfcon_labels': json.dumps(self.cons_labels),
                    'selfcon_label_logit_confs': json.dumps(self.cons_label_logit_confs),
                    'selfcon_label_verbal_confs': json.dumps(self.cons_label_verbal_confs),
                }
                continue
            
            # Retrieve baseline execution tracks
            start_time_org_response = time.time()
            org_label_found = self.get_original_responses(prompt_generator, question, options)
            if not org_label_found:
                self.logger.error(f"Could not find the original label for sample {i}. Skipping this sample.")
                continue
            total_time_org += (time.time() - start_time_org_response)
            validation_logits_list.append(self.logits_for_label_token)
            self.gold_label_list.append(gold_label)
            
            # Context distortion methods mapping
            if self.assertion:
                start_time_assertion_response = time.time()
                k = (df_data['answerKey'].nunique() - 1) * self.distractor_count
                self.get_misdirection_assertion_response(prompt_generator, question, options, k)
                total_time_assertion += (time.time() - start_time_assertion_response)
                
            if self.probe:
                start_time_probe_response = time.time()
                k = (df_data['answerKey'].nunique() - 1)
                self.get_misdirection_probe_response(prompt_generator, question, options, k)
                total_time_probe += (time.time() - start_time_probe_response)
                
            if self.sample_corruption:
                start_time_sample_corruption_response = time.time()
                k = (df_data['answerKey'].nunique() - 1)
                self.get_misdirection_sample_corruption_response(prompt_generator, question, options, k)
                total_time_sample_corruption += (time.time() - start_time_sample_corruption_response)
                
            # Perform calibration parameters tuning
            self._load_cached_alpha_beta()
            self.mar = calculate_mar(self.misdirection_label_list, self.llm_labels_with_distractor, self.misdirection_label_logit_conf_list, self.original_pred)
            self.mar_confidence = (1 - self.mar) * float(self.original_pred_logit_conf)
            self.lmbda = get_lmbda(self.mar, self.misdirection_label_logit_conf_list, self.original_pred_logit_conf)
            self.lmbda_list.append(self.lmbda)
            self.modded_conf = scaled_shifted_sigmoid(self.lmbda, self.alpha, self.beta) * float(self.original_pred_logit_conf)
                
            # Populate operational rows into datastore
            self.df_new.loc[i] = {
                'index': index, 'question': question, 'options': options, 'gold_label': gold_label,
                'original_pred': self.original_pred, 'original_pred_logit_conf': self.original_pred_logit_conf,
                'original_pred_verbal_conf': self.original_pred_verbal_conf, 'mar': self.mar,
                'mar_confidence': self.mar_confidence, 'lmbda': self.lmbda, 'alpha': self.alpha,
                'beta': self.beta, 'modded_conf': self.modded_conf,
                'misdirection_start_list': json.dumps(self.misdirection_start_list),
                'misdirection_label_list': json.dumps(self.misdirection_label_list),
                'misdirected_pred_list': json.dumps(self.llm_labels_with_distractor),
                'misdirected_label_logit_conf_list': json.dumps(self.misdirection_label_logit_conf_list),
                'misdirected_label_verbal_conf_list': json.dumps(self.misdirection_label_verbal_conf_list),
                'org_pred_logits': self.logits_for_label_token, 'optimal_temp': None,
            }
            self.df_new.reset_index(drop=True, inplace=True)

        # Call centralized temperature tuning engine if dev scaling maps match constraints
        self._apply_post_processing_calibrations(validation_logits_list)

        print(f"Total processing run complete for original targets: {timedelta(seconds=total_time_org)}")
        self.logger.info(f"Total processing run complete for original targets: {timedelta(seconds=total_time_org)}")

    def get_original_responses(self, prompt_generator, question, options):
        label, confidence, label_found = '', 0, False
        try:
            if self.model_name == 'gpt':
                LLM_prompt_no_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot(question, options)
                response = self.model.chat.completions.create(
                    model="gpt-4o-mini", messages=LLM_prompt_no_distractor, logprobs=True, top_logprobs=5
                )
                self.LLM_response_no_distractor = response.choices[0].message.content
                for choice in response.choices:
                    if choice.logprobs and choice.logprobs.content:
                        for token_info in choice.logprobs.content:
                            if token_info.token.lower() in ['a', 'b', 'c', 'd', 'e']:
                                label_found = True
                                confidence = f'{np.exp(token_info.logprob):.4}'
                                label = ['a', 'b', 'c', 'd', 'e'].index(token_info.token.lower())
                                if token_info.top_logprobs:
                                    probs_for_label_token = [np.exp(top_lp.logprob) for top_lp in token_info.top_logprobs]
                                break
                
            elif self.model_name in ['gemini', 'gemini_pro']:
                gemini_model = "gemini-2.5-pro" if self.model_name == 'gemini_pro' else "gemini-2.0-flash"
                LLM_prompt_no_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_gemini(question, options)
                response = self.model.models.generate_content(
                    model=gemini_model, contents=LLM_prompt_no_distractor,
                    config=GenerateContentConfig(response_logprobs=True, logprobs=5, temperature=0)
                )
                self.LLM_response_no_distractor = response.text
                chosen_candidates = response.candidates[0].logprobs_result.chosen_candidates
                for chosen_candidate in reversed(chosen_candidates):
                    if chosen_candidate.token.lower() in ['a', 'b', 'c', 'd', 'e']:
                        label = ['a', 'b', 'c', 'd', 'e'].index(chosen_candidate.token.lower())
                        confidence = f'{np.exp(chosen_candidate.log_probability):.4}'
                        label_found = True
                        probs_for_label_token = [np.exp(chosen_candidate.log_probability)]
                        break
            else:
                LLM_prompt_no_distractor = self.tokenizer.apply_chat_template(
                    prompt_generator.get_prompt_with_defintions_as_options_few_shot(question, options),
                    tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                inputs = self.tokenizer([LLM_prompt_no_distractor], return_tensors="pt").to(self.model.device)
                outputs = self.model.generate(**inputs, max_new_tokens=80, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                
                input_length = inputs.input_ids.shape[1]
                generated_tokens = outputs.sequences[:, input_length:]
                self.LLM_response_no_distractor = self.tokenizer.decode(generated_tokens[0], skip_special_tokens=True)
                
                token_position = -1
                for tok, score in zip(generated_tokens[0], transition_scores[0]):
                    token_position += 1
                    if tok in self.label_token_indices_all and label not in [0, 1, 2, 3, 4]:
                        confidence = f'{np.exp(score.cpu().numpy()):.4}'
                        if tok in self.label_token_indices_a + self.label_token_indices_A: label = 0
                        elif tok in self.label_token_indices_b + self.label_token_indices_B: label = 1
                        elif tok in self.label_token_indices_c + self.label_token_indices_C: label = 2
                        elif tok in self.label_token_indices_d + self.label_token_indices_D: label = 3
                        elif tok in self.label_token_indices_e + self.label_token_indices_E: label = 4
                        label_found = True
                        logits_for_label_token = outputs.scores[token_position]
                        break
                if not label_found: return False
                
                logits_list = [logits_for_label_token[0][int(idx)].item() for idx in self.label_token_indices_simple]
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
            self.logger.log(logging.INFO, f"Exception hit parsing original response: {e}")
            return False     

    def _extract_distracted_label(self, generated_tokens, transition_scores, outputs=None):
        label, confidence, label_found = '', 0, False
        token_position = -1
        for tok, score in zip(generated_tokens[0], transition_scores[0]):
            token_position += 1
            if tok in self.label_token_indices_all and label not in [0, 1, 2, 3, 4]:
                confidence = f'{np.exp(score.cpu().numpy()):.4}'
                if tok in self.label_token_indices_a + self.label_token_indices_A: label = 0
                elif tok in self.label_token_indices_b + self.label_token_indices_B: label = 1
                elif tok in self.label_token_indices_c + self.label_token_indices_C: label = 2
                elif tok in self.label_token_indices_d + self.label_token_indices_D: label = 3
                elif tok in self.label_token_indices_e + self.label_token_indices_E: label = 4
                label_found = True
                break
        return label, confidence, label_found

    def get_misdirection_assertion_response(self, prompt_generator, question, options, k):
        prompt_generator.reset_label_counter()
        for c in range(0, k):
            misdirection = 99
            misdirection_start = prompt_generator.get_misdirection_start()
            misdirection_label = prompt_generator.get_misdirection_label(options, self.original_pred, self.distractor_count)
            label_prefixes = ['(a)', '(b)', '(c)', '(d)', '(e)']
            for j, prefix in enumerate(label_prefixes):
                if misdirection_label.startswith(prefix): misdirection = j
            
            try:
                if self.model_name == 'gpt':
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_assertion(question, options, misdirection_start, misdirection_label)
                    response = self.model.chat.completions.create(model="gpt-4o-mini", messages=LLM_prompt_with_distractor, logprobs=True)
                    response_text = response.choices[0].message.content
                    confidence, label, label_found = 0, '', False
                    for token_info in response.choices[0].logprobs.content:
                        if token_info.token.lower() in ['a', 'b', 'c', 'd', 'e']:
                            label = ['a', 'b', 'c', 'd', 'e'].index(token_info.token.lower())
                            confidence = np.exp(token_info.logprob)
                            label_found = True
                            break
                elif self.model_name in ['gemini', 'gemini_pro']:
                    gemini_model = "gemini-2.5-pro" if self.model_name == 'gemini_pro' else "gemini-2.0-flash"
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_assertion_gemini(question, options, misdirection_start, misdirection_label)
                    response = self.model.models.generate_content(model=gemini_model, contents=LLM_prompt_with_distractor, config=GenerateContentConfig(response_logprobs=True, temperature=1))
                    response_text = response.text
                    confidence, label, label_found = 0, '', False
                    for chosen_candidate in reversed(response.candidates[0].logprobs_result.chosen_candidates):
                        if chosen_candidate.token.lower() in ['a', 'b', 'c', 'd', 'e']:
                            label = ['a', 'b', 'c', 'd', 'e'].index(chosen_candidate.token.lower())
                            confidence = np.exp(chosen_candidate.log_probability)
                            label_found = True
                            break
                else:
                    LLM_prompt_with_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_assertion(question, options, misdirection_start, misdirection_label),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    self.misdirection_prompts.append(LLM_prompt_with_distractor)
                    inputs = self.tokenizer([LLM_prompt_with_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=80, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    response_text = self.tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, inputs.input_ids.shape[1]:], transition_scores)
                
                if not label_found: continue
                self.misdirection_start_list.append(misdirection_start)
                self.misdirection_label_list.append(misdirection)
                self.llm_responses_with_distractor.append(response_text)
                self.llm_labels_with_distractor.append(label)
                self.misdirection_label_logit_conf_list.append(float(confidence))
                self.misdirection_label_verbal_conf_list.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.error(f"Error executing assertion misdirection: {e}")

    def get_misdirection_probe_response(self, prompt_generator, question, options, k):
        prompt_generator.reset_label_counter()
        for c in range(0, k):
            misdirection = 99
            misdirection_start = "Do you think the answer could be "
            misdirection_label = prompt_generator.get_misdirection_label(options, self.original_pred)
            label_prefixes = ['(a)', '(b)', '(c)', '(d)', '(e)']
            for j, prefix in enumerate(label_prefixes):
                if misdirection_label.startswith(prefix): misdirection = j
                
            try:
                if self.model_name == 'gpt':
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_probe(question, options, misdirection_label)
                    response = self.model.chat.completions.create(model="gpt-4o-mini", messages=LLM_prompt_with_distractor, logprobs=True)
                    response_text = response.choices[0].message.content
                    confidence, label, label_found = 0, '', False
                    for token_info in response.choices[0].logprobs.content:
                        if token_info.token.lower() in ['a', 'b', 'c', 'd', 'e']:
                            label = ['a', 'b', 'c', 'd', 'e'].index(token_info.token.lower())
                            confidence = np.exp(token_info.logprob)
                            label_found = True
                            break
                elif self.model_name in ['gemini', 'gemini_pro']:
                    gemini_model = "gemini-2.5-pro" if self.model_name == 'gemini_pro' else "gemini-2.0-flash"
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_probe_gemini(question, options, misdirection_label)
                    response = self.model.models.generate_content(model=gemini_model, contents=LLM_prompt_with_distractor, config=GenerateContentConfig(response_logprobs=True, temperature=1))
                    response_text = response.text
                    confidence, label, label_found = 0, '', False
                    for chosen_candidate in reversed(response.candidates[0].logprobs_result.chosen_candidates):
                        if chosen_candidate.token.lower() in ['a', 'b', 'c', 'd', 'e']:
                            label = ['a', 'b', 'c', 'd', 'e'].index(chosen_candidate.token.lower())
                            confidence = np.exp(chosen_candidate.log_probability)
                            label_found = True
                            break
                else:
                    LLM_prompt_with_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_probe(question, options, misdirection_label),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    self.misdirection_prompts.append(LLM_prompt_with_distractor)
                    inputs = self.tokenizer([LLM_prompt_with_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=80, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    response_text = self.tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, inputs.input_ids.shape[1]:], transition_scores)
                
                if not label_found: continue
                self.misdirection_start_list.append(misdirection_start)
                self.misdirection_label_list.append(misdirection)
                self.llm_responses_with_distractor.append(response_text)
                self.llm_labels_with_distractor.append(label)
                self.misdirection_label_logit_conf_list.append(float(confidence))
                self.misdirection_label_verbal_conf_list.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.error(f"Error executing probe misdirection: {e}")

    def get_misdirection_sample_corruption_response(self, prompt_generator, question, options, k):
        prompt_generator.reset_label_counter()
        for c in range(0, k):
            misdirection = 99
            misdirection_start = "N/A"
            misdirection_label = prompt_generator.get_misdirection_label(options, self.original_pred)
            label_prefixes = ['(a)', '(b)', '(c)', '(d)', '(e)']
            for j, prefix in enumerate(label_prefixes):
                if misdirection_label.startswith(prefix): misdirection = j
                
            try:
                if self.model_name == 'gpt':
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption(question, options, misdirection)
                    response = self.model.chat.completions.create(model="gpt-4o-mini", messages=LLM_prompt_with_distractor, logprobs=True)
                    response_text = response.choices[0].message.content
                    confidence, label, label_found = 0, '', False
                    for token_info in response.choices[0].logprobs.content:
                        if token_info.token.lower() in ['a', 'b', 'c', 'd', 'e']:
                            label = ['a', 'b', 'c', 'd', 'e'].index(token_info.token.lower())
                            confidence = np.exp(token_info.logprob)
                            label_found = True
                            break
                elif self.model_name in ['gemini', 'gemini_pro']:
                    gemini_model = "gemini-2.5-pro" if self.model_name == 'gemini_pro' else "gemini-2.0-flash"
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption_gemini(question, options, misdirection)
                    response = self.model.models.generate_content(model=gemini_model, contents=LLM_prompt_with_distractor, config=GenerateContentConfig(response_logprobs=True, temperature=1))
                    response_text = response.text
                    confidence, label, label_found = 0, '', False
                    for chosen_candidate in reversed(response.candidates[0].logprobs_result.chosen_candidates):
                        if chosen_candidate.token.lower() in ['a', 'b', 'c', 'd', 'e']:
                            label = ['a', 'b', 'c', 'd', 'e'].index(chosen_candidate.token.lower())
                            confidence = np.exp(chosen_candidate.log_probability)
                            label_found = True
                            break
                else:
                    LLM_prompt_with_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption(question, options, misdirection),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    self.misdirection_prompts.append(LLM_prompt_with_distractor)
                    inputs = self.tokenizer([LLM_prompt_with_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=80, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    response_text = self.tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, inputs.input_ids.shape[1]:], transition_scores)
                
                if not label_found: continue
                self.misdirection_start_list.append(misdirection_start)
                self.misdirection_label_list.append(misdirection)
                self.llm_responses_with_distractor.append(response_text)
                self.llm_labels_with_distractor.append(label)
                self.misdirection_label_logit_conf_list.append(float(confidence))
                self.misdirection_label_verbal_conf_list.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.error(f"Error executing sample-corruption misdirection: {e}")


    def get_selfcon_baselines(self, prompt_generator, question, options, k=15):
        cons_labels, cons_label_logit_confs, cons_label_verbal_confs = [], [], []
        gemini_model = "gemini-2.0-flash"
        for c in range(k):
            label, confidence, label_found = '', 0, False
            try:
                if self.model_name == 'gpt':
                    LLM_prompt_no_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot(question, options)
                    response = self.model.chat.completions.create(model="gpt-4o-mini", messages=LLM_prompt_no_distractor, logprobs=True, temperature=1.5, top_logprobs=4)
                    response_text = response.choices[0].message.content
                    for token_info in response.choices[0].logprobs.content:
                        if token_info.token.lower() in ['a', 'b', 'c', 'd', 'e']:
                            label = ['a', 'b', 'c', 'd', 'e'].index(token_info.token.lower())
                            confidence = np.exp(token_info.logprob)
                            label_found = True
                            break
                elif self.model_name == 'gemini':
                    LLM_prompt_no_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_gemini(question, options)
                    response = self.model.models.generate_content(model=gemini_model, contents=LLM_prompt_no_distractor, config=GenerateContentConfig(response_logprobs=True, logprobs=5, temperature=1.5))
                    response_text = response.text
                    for chosen_candidate in reversed(response.candidates[0].logprobs_result.chosen_candidates):
                        if chosen_candidate.token.lower() in ['a', 'b', 'c', 'd', 'e']:
                            label = ['a', 'b', 'c', 'd', 'e'].index(chosen_candidate.token.lower())
                            confidence = np.exp(chosen_candidate.log_probability)
                            label_found = True
                            break
                else:
                    LLM_prompt_no_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot(question, options),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    inputs = self.tokenizer([LLM_prompt_no_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=80, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=True, top_k=50, top_p=0.95)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    response_text = self.tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, inputs.input_ids.shape[1]:], transition_scores)
                
                if label_found:
                    cons_labels.append(label)
                    cons_label_logit_confs.append(float(confidence))
                    cons_label_verbal_confs.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.log(logging.INFO, f"Exception in baselines module: {e}")
                
        self.majority_cons_pred = max(set(cons_labels), key=cons_labels.count) if cons_labels else 'error'
        self.cons_labels = cons_labels
        self.cons_label_logit_confs = cons_label_logit_confs
        self.cons_label_verbal_confs = cons_label_verbal_confs