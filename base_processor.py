import os
import time
import logging
import json
import torch  # type: ignore
import torch.nn.functional as F  # type: ignore
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from datetime import timedelta

# Imports from your utility files
from alpha_beta_finder import alpha_beta_ece, scaled_shifted_sigmoid, get_lmbda
from self_con import SelfCon
from temperature_scale import temperature_scale
from utils import check_regex, my_softmax, calculate_mar


def _get_normalized_lmbda(lmbda_values_dev):
    max_dev = np.max(lmbda_values_dev)
    min_dev = np.min(lmbda_values_dev)
    lmbda_min = min_dev
    lmbda_max = max_dev
    normalized_lmbda_dev = (lmbda_values_dev - min_dev) * 10/ (max_dev - min_dev + 1e-15)
    # print(f"New dev lmbda range: {normalized_lmbda_dev.min():.4f} to {normalized_lmbda_dev.max():.4f}")
    return normalized_lmbda_dev, lmbda_min, lmbda_max

class BaseProcessor(ABC):
    def __init__(self, dev, output_path, task, model_name, model, tokenizer, temp_scale, 
                 selfcon_baselines, assertion_status, probe_status, sample_corruption_status, 
                 all_distractor_status, distractor_count, verbose):
        
        self.dev = dev
        self.output_directory = output_path
        self.task = task
        self.model_name = model_name
        self.model = model
        self.tokenizer = tokenizer
        self.temp_scale = temp_scale
        self.selfcon_baselines = selfcon_baselines
        
        # Operational states
        self.assertion = assertion_status
        self.probe = probe_status
        self.sample_corruption = sample_corruption_status
        self.all_distractors = all_distractor_status
        self.distractor_count = distractor_count
        self.verbose = verbose
        
        # Datastores
        self.df_new = pd.DataFrame()
        self.df_selfcon_baselines = pd.DataFrame()
        
        # Accumulators
        self.lmbda_list = []
        self.gold_label_list = []
        self.org_pred_list = []
        self.original_pred_logit_conf_list = []
        self.probs_for_label_token_list = []
        self.logits_for_label_token = []
        
        # State placeholders updated iteratively
        self.original_pred = ''
        self.original_pred_logit_conf = 999
        self.original_pred_verbal_conf = 999
        self.mar = 0
        self.mar_confidence = 999
        self.lmbda = 0
        self.alpha = 0
        self.beta = 1
        self.modded_conf = 0
        
        # Iteration-level distractors tracking
        self.misdirection_start_list = []
        self.misdirection_label_list = []
        self.llm_responses_with_distractor = []
        self.misdirection_prompts = []
        self.misdirection_label_logit_conf_list = []
        self.misdirection_label_verbal_conf_list = []
        self.llm_labels_with_distractor = []
        
        # Self-consistency trackers
        self.cons_labels = []
        self.cons_label_logit_confs = []
        self.cons_label_verbal_confs = []
        self.majority_cons_pred = ''

        # Dynamic mapping components
        if self.all_distractors:
            self.assertion = True
            self.probe = True
            self.sample_corruption = True
            
        self.misdirection_types = ""
        if self.assertion: self.misdirection_types += "assertion_"
        if self.probe: self.misdirection_types += "probe_"
        if self.sample_corruption: self.misdirection_types += "sample_corruption_"
        if self.temp_scale: self.misdirection_types += "temp_scale_"
        
        # Logging engine instantiation
        suffix = "dev.txt" if self.dev else "test.txt"
        logging.basicConfig(
            filename=os.path.join(self.output_directory, f'log_{self.model_name}_{self.task}_{self.misdirection_types}_{suffix}'),
            filemode='w',
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        self.logger = logging.getLogger()
        
        # Map vocabulary filters out dynamically if tokenizer is present
        if self.tokenizer:
            self._setup_token_indices()

    def _setup_token_indices(self):
        vocab = self.tokenizer.get_vocab()
        
        def extract_variants(char):
            variants = [char, f'({char}', f'{char})', f'({char})', f'Ġ{char}']
            return [vocab.get(v) for variants_list in [variants, [char.upper(), f'({char.upper()}', f'{char.upper()})', f'({char.upper()})', f'Ġ{char.upper()}']] for v in variants_list if vocab.get(v) is not None]

        self.label_token_indices_a = extract_variants('a')
        self.label_token_indices_b = extract_variants('b')
        self.label_token_indices_c = extract_variants('c')
        self.label_token_indices_d = extract_variants('d')
        self.label_token_indices_e = extract_variants('e')
        self.label_token_indices_f = extract_variants('f')
        self.label_token_indices_g = extract_variants('g')

        # Uppercase-only lists, used by tasks whose options are written "A)", "B)", ... (for example AQuA)
        def extract_uppercase_variants(char):
            upper = char.upper()
            variants = [upper, f'({upper}', f'{upper})', f'({upper})', f'Ġ{upper}']
            token_ids = []
            for variant in variants:
                token_id = vocab.get(variant)
                if token_id is not None:
                    token_ids.append(token_id)
            return token_ids

        self.label_token_indices_A = extract_uppercase_variants('a')
        self.label_token_indices_B = extract_uppercase_variants('b')
        self.label_token_indices_C = extract_uppercase_variants('c')
        self.label_token_indices_D = extract_uppercase_variants('d')
        self.label_token_indices_E = extract_uppercase_variants('e')
        self.label_token_indices_F = extract_uppercase_variants('f')
        self.label_token_indices_G = extract_uppercase_variants('g')
        
        # Simple evaluation maps
        self.label_token_indices_simple = [vocab.get('a'), vocab.get('b'), vocab.get('c'), vocab.get('d'), vocab.get('e')]
        self.label_token_indices_simple = [t for t in self.label_token_indices_simple if t is not None]
        
        self.label_token_indices_all = (
            self.label_token_indices_a + self.label_token_indices_b + 
            self.label_token_indices_c + self.label_token_indices_d + self.label_token_indices_e
        )

    def _reset_sample_state(self):
        """Prepares internal collectors ahead of a new dataset sample processing cycle."""
        self.llm_responses_with_distractor = []
        self.llm_labels_with_distractor = []
        self.misdirection_start_list = []
        self.misdirection_label_list = []
        self.misdirection_label_logit_conf_list = []
        self.misdirection_label_verbal_conf_list = []
        self.misdirection_prompts = []
        self.original_pred = ''
        self.original_pred_logit_conf = 999
        self.original_pred_verbal_conf = 999


    def _load_cached_alpha_beta(self):
        """Extracts pre-computed alpha/beta constraints from historical execution states."""
        if not self.dev and not self.temp_scale:
            dev_path = os.path.join(self.output_directory, f'output_{self.model_name}_{self.task}_{self.misdirection_types}_dev.json')
            if os.path.exists(dev_path):
                try:
                    self.logger.log(logging.INFO, f'Loading cached alpha/beta parameters from: {dev_path}')
                    df_alpha_beta = pd.read_json(dev_path, orient='records', lines=True)
                    self.alpha = df_alpha_beta.at[0, 'alpha']
                    self.beta = df_alpha_beta.at[0, 'beta']
                    self.lmbda_min = df_alpha_beta.at[0, 'lmbda_min']
                    self.lmbda_max = df_alpha_beta.at[0, 'lmbda_max']
                    self.logger.log(logging.INFO, f'Using alpha: {self.alpha} and beta: {self.beta}, lmbda_min: {self.lmbda_min}, lmbda_max: {self.lmbda_max} from dev file.')
                except Exception as e:
                    self.logger.warning(f"Failed parsing cached alpha/beta parameters: {e}")
            return True
        else:
            self.logger.log(logging.INFO, "No cached alpha/beta parameters loaded; using default values.")
            self.alpha = 0
            self.beta = 1
            return False

    def _apply_post_processing_calibrations(self, validation_logits_list):
        """Applies mathematical optimization loops (Temperature scaling or ECE parameter lookups)."""
        # 1. Temperature Scaling Calculations
        if self.dev and self.temp_scale:
            validation_logits_tensor = torch.tensor(validation_logits_list)
            temp_scaled_values = temperature_scale(validation_logits_tensor, self.gold_label_list, task=self.task)
            optimal_temp = temp_scaled_values.temperature
            self.logger.log(logging.INFO, f"Optimal temp: {optimal_temp}")
            
            for idx in range(len(self.df_new)):
                self.df_new.at[idx, 'org_pred_logits'] = validation_logits_tensor[idx].tolist()
                self.df_new.at[idx, 'optimal_temp'] = optimal_temp
                
        elif not self.dev and self.temp_scale:
            dev_path = os.path.join(self.output_directory, f'output_{self.model_name}_{self.task}_{self.misdirection_types}_dev.json')
            optimal_temp = 1.0
            if os.path.exists(dev_path):
                try:
                    optimal_temp = pd.read_json(dev_path, orient='records', lines=True).at[0, 'optimal_temp']
                except Exception:
                    pass
            self.df_new['scaled_conf'] = 99.0
            for idx in range(len(self.df_new)):
                self.df_new.at[idx, 'org_pred_logits'] = validation_logits_list[idx]
                self.df_new.at[idx, 'optimal_temp'] = optimal_temp
                scaled_logits = np.array(validation_logits_list[idx]) / optimal_temp
                scaled_conf = F.softmax(torch.tensor(scaled_logits), dim=-1)
                self.df_new.at[idx, 'scaled_conf'] = torch.max(scaled_conf).item()

        # 2. Alpha/Beta Sigmoid Tuning Optimization
        if self.dev and not self.temp_scale:
            self.lmbda_list, self.lmbda_min, self.lmbda_max = _get_normalized_lmbda(self.lmbda_list)
            best_alpha, best_beta = alpha_beta_ece(
                self.lmbda_list, self.probs_for_label_token_list, self.gold_label_list, 
                self.original_pred_logit_conf_list, self.org_pred_list, self.task
            )
            for idx in self.df_new.index:
                lmbda_val = self.df_new.at[idx, 'lmbda']
                self.df_new.at[idx, 'alpha'] = best_alpha
                self.df_new.at[idx, 'beta'] = best_beta
                self.df_new.at[idx, 'lmbda_min'] = self.lmbda_min
                self.df_new.at[idx, 'lmbda_max'] = self.lmbda_max
                self.df_new.at[idx, 'modded_conf'] = scaled_shifted_sigmoid(lmbda_val, best_alpha, best_beta) * float(self.df_new.at[idx, 'original_pred_logit_conf'])

    @abstractmethod
    def get_all_responses(self, df_data):
        pass