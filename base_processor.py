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



class BaseProcessor(ABC):
    """
    Runs the model on each sample, first on the original prompt and then on
    the distracted prompts, and records the raw outputs. It does no
    calibration; scripts/evaluate.py computes mu, lambda, alpha, beta and the
    metrics from the saved outputs.
    """
    def __init__(self, dev, output_path, task, model_name, model, tokenizer,
                 selfcon_baselines, assertion_status, probe_status, sample_corruption_status,
                 all_distractor_status, distractor_count, verbose):

        self.dev = dev
        self.output_directory = output_path
        self.task = task
        self.model_name = model_name
        self.model = model
        self.tokenizer = tokenizer
        self.selfcon_baselines = selfcon_baselines
        
        # Operational states
        self.assertion = assertion_status
        self.probe = probe_status
        self.sample_corruption = sample_corruption_status
        self.all_distractors = all_distractor_status
        self.distractor_count = distractor_count
        self.verbose = verbose
        
        # One dictionary per sample; turned into a table by get_outputs()
        self.output_rows = []
        self.selfcon_rows = []

        # Accumulators
        self.gold_label_list = []
        self.org_pred_list = []
        self.original_pred_logit_conf_list = []
        self.probs_for_label_token_list = []
        self.logits_for_label_token = []
        
        # State placeholders updated iteratively
        self.original_pred = ''
        self.original_pred_logit_conf = 999
        self.original_pred_verbal_conf = 999
        # Distracted replies with no readable label; they are not recorded
        self.num_unparsed_distracted = 0
        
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
        self.num_unparsed_distracted = 0

    def _record_sample(self, index, question, options, gold_label):
        """Store the raw outputs of the current sample."""
        self.output_rows.append({
            'index': index,
            'question': question,
            'options': options,
            'gold_label': gold_label,
            'original_pred': self.original_pred,
            'original_pred_logit_conf': self.original_pred_logit_conf,
            'original_pred_verbal_conf': self.original_pred_verbal_conf,
            'misdirection_start_list': json.dumps(self.misdirection_start_list),
            'misdirection_label_list': json.dumps(self.misdirection_label_list),
            'misdirected_pred_list': json.dumps(self.llm_labels_with_distractor),
            'misdirected_label_logit_conf_list': json.dumps(self.misdirection_label_logit_conf_list),
            'misdirected_label_verbal_conf_list': json.dumps(self.misdirection_label_verbal_conf_list),
            'org_pred_logits': self.logits_for_label_token,
            'num_unparsed_distracted': self.num_unparsed_distracted,
        })

    def _record_selfcon_sample(self, index, question, options, gold_label):
        """Store the sampled answers of the current sample for the self-consistency baselines."""
        self.selfcon_rows.append({
            'index': index,
            'question': question,
            'options': options,
            'gold_label': gold_label,
            'selfcon_labels': json.dumps(self.cons_labels),
            'selfcon_label_logit_confs': json.dumps(self.cons_label_logit_confs),
            'selfcon_label_verbal_confs': json.dumps(self.cons_label_verbal_confs),
        })

    def get_outputs(self):
        """All recorded samples as a table (self-consistency samples with --selfcon_baselines)."""
        if self.selfcon_baselines:
            return pd.DataFrame(self.selfcon_rows)
        return pd.DataFrame(self.output_rows)

    @abstractmethod
    def get_all_responses(self, df_data):
        pass