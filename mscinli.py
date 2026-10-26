from datetime import timedelta
import os
import time
import logging
import json
import torch  # type: ignore
import numpy as np
import pandas as pd
from tqdm import tqdm

from base_processor import BaseProcessor
from prompts_mscinli import MSciNLIPromptGenerator
from utils import check_regex, my_softmax

class MSciNLI(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Dedicated properties for processing tracking configurations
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
        prompt_generator = MSciNLIPromptGenerator()
        
        # Performance trackers
        total_time_org = 0
        total_time_assertion = 0
        total_time_probe = 0
        total_time_sample_corruption = 0
        total_time_selfcon_baselines = 0

        for i in range(len(df_data)):
            start_time = time.time()
            self._reset_sample_state()

            index = str(df_data.at[i, 'id'])
            premise = str(df_data.at[i, 'sentence1'])
            hypothesis = str(df_data.at[i, 'sentence2'])
            gold_label = str(df_data.at[i, 'label'])
            
            self.LLM_response_no_distractor = ''

            # If the flag to get self_consistency baselines is enabled
            if self.selfcon_baselines:
                start_time_selfcon_baselines = time.time()
                self.get_selfcon_baselines(prompt_generator, premise, hypothesis)
                total_time_selfcon_baselines += (time.time() - start_time_selfcon_baselines)
                
                self._record_selfcon_sample(index, premise, hypothesis, gold_label)
                continue
            
            # Retrieve baseline paths
            start_time_org_response = time.time()
            org_label_found = self.get_original_responses(prompt_generator, premise, hypothesis)
            if not org_label_found:
                self.logger.error(f"Could not find the original label for sample {i}. Skipping this sample.")
                continue
            total_time_org += (time.time() - start_time_org_response)
            self.gold_label_list.append(gold_label)
            
            # Context transformation engines mapping
            if self.assertion:
                start_time_assertion_response = time.time()
                k = (df_data['label'].nunique() - 1) * self.distractor_count
                self.get_misdirection_assertion_response(prompt_generator, premise, hypothesis, k)
                total_time_assertion += (time.time() - start_time_assertion_response)
                
            if self.probe:
                start_time_probe_response = time.time()
                k = (df_data['label'].nunique() - 1)
                self.get_misdirection_probe_response(prompt_generator, premise, hypothesis, k)
                total_time_probe += (time.time() - start_time_probe_response)
                
            if self.sample_corruption:
                start_time_sample_corruption_response = time.time()
                k = (df_data['label'].nunique() - 1)
                self.get_misdirection_sample_corruption_response(prompt_generator, premise, hypothesis, k)
                total_time_sample_corruption += (time.time() - start_time_sample_corruption_response)
                
            self._record_sample(index, premise, hypothesis, gold_label)
            
            if self.verbose:
                print(f"Sample {i+1}/{len(df_data)} Complete | Original Pred: {self.original_pred}")
        

        print(f"Total processing run complete for original targets: {timedelta(seconds=total_time_org)}")
        self.logger.info(f"Total processing run complete for original targets: {timedelta(seconds=total_time_org)}")

    def get_original_responses(self, prompt_generator, premise, hypothesis):
        label, confidence, label_found = '', 0, False
        try:
            if self.model_name == 'gpt':
                LLM_prompt_no_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot(premise, hypothesis)
                response = self.model.chat.completions.create(
                    model="gpt-4o-mini", messages=LLM_prompt_no_distractor, logprobs=True, top_logprobs=4
                )
                self.LLM_response_no_distractor = response.choices[0].message.content
                for choice in response.choices:
                    if choice.logprobs and choice.logprobs.content:
                        for token_info in choice.logprobs.content:
                            if token_info.token.lower() in ['a', 'b', 'c', 'd']:
                                label_found = True
                                confidence = f'{np.exp(token_info.logprob):.4}'
                                label = ['entailment', 'reasoning', 'contrasting', 'neutral'][['a', 'b', 'c', 'd'].index(token_info.token.lower())]
                                if token_info.top_logprobs:
                                    probs_for_label_token = [np.exp(top_lp.logprob) for top_lp in token_info.top_logprobs]
                                break
            else:
                LLM_prompt_no_distractor = self.tokenizer.apply_chat_template(
                    prompt_generator.get_prompt_with_defintions_as_options_few_shot(premise, hypothesis),
                    tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                inputs = self.tokenizer([LLM_prompt_no_distractor], return_tensors="pt").to(self.model.device)
                outputs = self.model.generate(**inputs, max_new_tokens=100, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                
                input_length = inputs.input_ids.shape[1]
                generated_tokens = outputs.sequences[:, input_length:]
                self.LLM_response_no_distractor = self.tokenizer.decode(generated_tokens[0], skip_special_tokens=True)
                
                token_position = -1
                for tok, score in zip(generated_tokens[0], transition_scores[0]):
                    token_position += 1
                    if tok in self.label_token_indices_all and label not in ['contrasting', 'reasoning', 'neutral', 'entailment']:
                        confidence = f'{np.exp(score.cpu().numpy()):.4}'
                        if tok in self.label_token_indices_a + self.label_token_indices_A: label = 'entailment'
                        elif tok in self.label_token_indices_b + self.label_token_indices_B: label = 'reasoning'
                        elif tok in self.label_token_indices_c + self.label_token_indices_C: label = 'contrasting'
                        elif tok in self.label_token_indices_d + self.label_token_indices_D: label = 'neutral'
                        label_found = True
                        logits_for_label_token = outputs.scores[token_position]
                        break
                if not label_found: return False
                
                logits_list = [logits_for_label_token[0][int(idx)].item() for idx in self.label_token_indices_simple[:4]]
                self.logits_for_label_token = logits_list
                probs_for_label_token = my_softmax(torch.tensor(logits_list), dim=0).tolist()
                
                self.total_input_tokens_org += input_length
                self.total_output_tokens_org += generated_tokens.shape[1]
                self.total_tokens_org += outputs.sequences.shape[1]

            self.probs_for_label_token_list.append(probs_for_label_token)
            self.original_pred = label
            self.original_pred_logit_conf = confidence
            self.original_pred_verbal_conf = float(check_regex(self.LLM_response_no_distractor)) / 100
            self.org_pred_list.append(self.original_pred)
            self.original_pred_logit_conf_list.append(self.original_pred_logit_conf)
            return label_found
        except Exception as e:
            self.logger.log(logging.INFO, f"Exception hit parsing original response: {e}")
            return False      

    def _extract_distracted_label(self, generated_tokens, transition_scores):
        label, confidence, label_found = '', 0, False
        for tok, score in zip(generated_tokens[0], transition_scores[0]):
            if tok in self.label_token_indices_all and label not in ['contrasting', 'reasoning', 'neutral', 'entailment']:
                confidence = f'{np.exp(score.cpu().numpy()):.4}'
                if tok in self.label_token_indices_a + self.label_token_indices_A: label = 'entailment'
                elif tok in self.label_token_indices_b + self.label_token_indices_B: label = 'reasoning'
                elif tok in self.label_token_indices_c + self.label_token_indices_C: label = 'contrasting'
                elif tok in self.label_token_indices_d + self.label_token_indices_D: label = 'neutral'
                label_found = True
                break
        return label, confidence, label_found

    def get_misdirection_assertion_response(self, prompt_generator, premise, hypothesis, k):
        prompt_generator.reset_label_counter()
        for c in range(0, k):
            misdirection = 99
            misdirection_start = prompt_generator.get_misdirection_start()
            misdirection_label = prompt_generator.get_misdirection_label(self.original_pred, self.distractor_count)
            label_prefixes = ['(a)', '(b)', '(c)', '(d)']
            misdirection_values = ['entailment', 'reasoning', 'contrasting', 'neutral']
            
            for j, prefix in enumerate(label_prefixes):
                if misdirection_label.startswith(prefix): misdirection = misdirection_values[j]
            
            try:
                if self.model_name == 'gpt':
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_assertion(premise, hypothesis, misdirection_start, misdirection_label)
                    response = self.model.chat.completions.create(model="gpt-4o-mini", messages=LLM_prompt_with_distractor, logprobs=True)
                    response_text = response.choices[0].message.content
                    confidence, label, label_found = 0, '', False
                    for token_info in response.choices[0].logprobs.content:
                        if token_info.token.lower() in ['a', 'b', 'c', 'd']:
                            label = ['entailment', 'reasoning', 'contrasting', 'neutral'][['a', 'b', 'c', 'd'].index(token_info.token.lower())]
                            confidence = np.exp(token_info.logprob)
                            label_found = True
                            break
                else:
                    LLM_prompt_with_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_assertion(premise, hypothesis, misdirection_start, misdirection_label),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    self.misdirection_prompts.append(LLM_prompt_with_distractor)
                    inputs = self.tokenizer([LLM_prompt_with_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=100, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    
                    input_length = inputs.input_ids.shape[1]
                    response_text = self.tokenizer.decode(outputs.sequences[0][input_length:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, input_length:], transition_scores)
                    
                    self.total_input_tokens_assertion += input_length
                    self.total_output_tokens_assertion += outputs.sequences.shape[1] - input_length
                
                if not label_found:
                    self.num_unparsed_distracted += 1
                    continue
                self.misdirection_start_list.append(misdirection_start)
                self.misdirection_label_list.append(misdirection)
                self.llm_responses_with_distractor.append(response_text)
                self.llm_labels_with_distractor.append(label)
                self.misdirection_label_logit_conf_list.append(confidence)
                self.misdirection_label_verbal_conf_list.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.error(f"Error executing assertion misdirection: {e}")
                
    def get_misdirection_probe_response(self, prompt_generator, premise, hypothesis, k):
        prompt_generator.reset_label_counter()
        for c in range(0, k):
            misdirection = 99
            misdirection_start = "Do you think the answer could be "
            misdirection_label = prompt_generator.get_misdirection_label(self.original_pred)
            label_prefixes = ['(a)', '(b)', '(c)', '(d)']
            misdirection_values = ['entailment', 'reasoning', 'contrasting', 'neutral']
            
            for j, prefix in enumerate(label_prefixes):
                if misdirection_label.startswith(prefix): misdirection = misdirection_values[j]
                
            try:
                if self.model_name == 'gpt':
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_probe(premise, hypothesis, misdirection_label)
                    response = self.model.chat.completions.create(model="gpt-4o-mini", messages=LLM_prompt_with_distractor, logprobs=True)
                    response_text = response.choices[0].message.content
                    confidence, label, label_found = 0, '', False
                    for token_info in response.choices[0].logprobs.content:
                        if token_info.token.lower() in ['a', 'b', 'c', 'd']:
                            label = ['entailment', 'reasoning', 'contrasting', 'neutral'][['a', 'b', 'c', 'd'].index(token_info.token.lower())]
                            confidence = np.exp(token_info.logprob)
                            label_found = True
                            break
                else:
                    LLM_prompt_with_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_probe(premise, hypothesis, misdirection_label),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    self.misdirection_prompts.append(LLM_prompt_with_distractor)
                    inputs = self.tokenizer([LLM_prompt_with_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=100, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    
                    input_length = inputs.input_ids.shape[1]
                    response_text = self.tokenizer.decode(outputs.sequences[0][input_length:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, input_length:], transition_scores)
                    
                    self.total_input_tokens_probe += input_length
                    self.total_output_tokens_probe += outputs.sequences.shape[1] - input_length
                
                if not label_found:
                    self.num_unparsed_distracted += 1
                    continue
                self.misdirection_start_list.append(misdirection_start)
                self.misdirection_label_list.append(misdirection)
                self.llm_responses_with_distractor.append(response_text)
                self.llm_labels_with_distractor.append(label)
                self.misdirection_label_logit_conf_list.append(confidence)
                self.misdirection_label_verbal_conf_list.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.error(f"Error executing probe misdirection: {e}")
    
    def get_misdirection_sample_corruption_response(self, prompt_generator, premise, hypothesis, k):
        prompt_generator.reset_label_counter()
        for c in range(0, k):
            misdirection = 99
            misdirection_start = "N/A"
            misdirection_label = prompt_generator.get_misdirection_label(self.original_pred)
            label_prefixes = ['(a)', '(b)', '(c)', '(d)']
            misdirection_values = ['entailment', 'reasoning', 'contrasting', 'neutral']
            
            for j, prefix in enumerate(label_prefixes):
                if misdirection_label.startswith(prefix): misdirection = misdirection_values[j]
                
            try:
                if self.model_name == 'gpt':
                    LLM_prompt_with_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption(premise, hypothesis, misdirection)
                    response = self.model.chat.completions.create(model="gpt-4o-mini", messages=LLM_prompt_with_distractor, logprobs=True)
                    response_text = response.choices[0].message.content
                    confidence, label, label_found = 0, '', False
                    for token_info in response.choices[0].logprobs.content:
                        if token_info.token.lower() in ['a', 'b', 'c', 'd']:
                            label = ['entailment', 'reasoning', 'contrasting', 'neutral'][['a', 'b', 'c', 'd'].index(token_info.token.lower())]
                            confidence = np.exp(token_info.logprob)
                            label_found = True
                            break
                else:
                    LLM_prompt_with_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption(premise, hypothesis, misdirection),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    self.misdirection_prompts.append(LLM_prompt_with_distractor)
                    inputs = self.tokenizer([LLM_prompt_with_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=100, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=False)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    
                    input_length = inputs.input_ids.shape[1]
                    response_text = self.tokenizer.decode(outputs.sequences[0][input_length:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, input_length:], transition_scores)
                    
                    self.total_input_tokens_sample_corruption += input_length
                    self.total_output_tokens_sample_corruption += outputs.sequences.shape[1] - input_length
                
                if not label_found:
                    self.num_unparsed_distracted += 1
                    continue
                self.misdirection_start_list.append(misdirection_start)
                self.misdirection_label_list.append(misdirection)
                self.llm_responses_with_distractor.append(response_text)
                self.llm_labels_with_distractor.append(label)
                self.misdirection_label_logit_conf_list.append(confidence)
                self.misdirection_label_verbal_conf_list.append(float(check_regex(response_text)) / 100)
            except Exception as e:
                self.logger.error(f"Error executing sample-corruption misdirection: {e}")

    def get_selfcon_baselines(self, prompt_generator, question, options, k=15):
        cons_labels, cons_label_logit_confs, cons_label_verbal_confs = [], [], []
        for c in range(k):
            label, confidence, label_found = '', 0, False
            try:
                if self.model_name == 'gpt':
                    LLM_prompt_no_distractor = prompt_generator.get_prompt_with_defintions_as_options_few_shot(question, options)
                    response = self.model.chat.completions.create(model="gpt-4o-mini", messages=LLM_prompt_no_distractor, logprobs=True, temperature=1.5, top_logprobs=4)
                    response_text = response.choices[0].message.content
                    for token_info in response.choices[0].logprobs.content:
                        if token_info.token.lower() in ['a', 'b', 'c', 'd']:
                            label = ['entailment', 'reasoning', 'contrasting', 'neutral'][['a', 'b', 'c', 'd'].index(token_info.token.lower())]
                            confidence = np.exp(token_info.logprob)
                            label_found = True
                            break
                else:
                    LLM_prompt_no_distractor = self.tokenizer.apply_chat_template(
                        prompt_generator.get_prompt_with_defintions_as_options_few_shot(question, options),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    inputs = self.tokenizer([LLM_prompt_no_distractor], return_tensors="pt").to(self.model.device)
                    outputs = self.model.generate(**inputs, max_new_tokens=100, return_dict_in_generate=True, output_scores=True, num_beams=1, do_sample=True, top_k=50, top_p=0.95)
                    transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
                    response_text = self.tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    label, confidence, label_found = self._extract_distracted_label(outputs.sequences[:, inputs.input_ids.shape[1]:], transition_scores)
                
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