"""
The per-sample loop shared by every task.

For each sample the processor asks the model the original question, then
asks it again under each distractor, and records the raw replies. It does
no calibration: scripts/evaluate.py computes mu, lambda, alpha, beta and the
metrics from the saved rows.
"""
import json
import logging
import time
from datetime import timedelta

import pandas as pd
from tqdm import tqdm

from calidist.parsing import get_verbal_confidence
from calidist.llm_backends import round_to_4_significant_digits

DISTRACTOR_STYLES = ["assertion", "probe", "sample_corruption"]

# The fixed opening of every probe and sample-corruption distractor
PROBE_START = "Do you think the answer could be "
SAMPLE_CORRUPTION_START = "N/A"

# Number of sampled answers for the self-consistency baselines
SELFCON_SAMPLES = 15


class Processor:
    def __init__(self, task, backend, distractor_styles, distractor_count,
                 selfcon_baselines=False, verbose=False, logger=None):
        """
        task: a Task from calidist.tasks
        backend: a backend from calidist.llm_backends
        distractor_styles: list taken from DISTRACTOR_STYLES
        distractor_count: m, how often each wrong label is used by assertion distractors
        verbose: report every answer (original, distracted, self-consistency) on the
                 terminal and in the log file
        """
        self.task = task
        self.backend = backend
        self.distractor_styles = distractor_styles
        self.distractor_count = distractor_count
        self.selfcon_baselines = selfcon_baselines
        self.verbose = verbose
        self.logger = logger or logging.getLogger(__name__)
        self.rows = []

    def run(self, df_data):
        """Process every sample and return the recorded rows as a table."""
        num_labels = self.task.get_num_labels(df_data)
        start_time = time.time()

        for row_number in tqdm(range(len(df_data)), desc=f"Processing {self.task.name}"):
            sample = self.task.read_sample(df_data, row_number)
            if self.selfcon_baselines:
                self.rows.append(self.process_selfcon_sample(sample))
            else:
                row = self.process_sample(sample, num_labels)
                if row is None:
                    self.logger.error(f"Could not find the original label for sample {row_number}. Skipping this sample.")
                    continue
                self.rows.append(row)
                self.report(f"Sample {row_number + 1}/{len(df_data)} done | original pred: {row['original_pred']} | "
                            f"{len(distracted_predictions(row))} distracted answers, "
                            f"{row['num_unparsed_distracted']} unreadable")

        elapsed = timedelta(seconds=time.time() - start_time)
        print(f"Processed {len(self.rows)} of {len(df_data)} samples in {elapsed}")
        self.logger.info(f"Processed {len(self.rows)} of {len(df_data)} samples in {elapsed}")
        return pd.DataFrame(self.rows)

    def report(self, message):
        """With verbose on, show a message on the terminal and write it to the log file."""
        if not self.verbose:
            return
        tqdm.write(message)
        self.logger.info(message)

    def ask(self, prompt, mode):
        if mode == "selfcon":
            max_new_tokens = self.task.selfcon_max_new_tokens
        else:
            max_new_tokens = self.task.max_new_tokens
        return self.backend.ask(prompt, mode, max_new_tokens)

    def process_sample(self, sample, num_labels):
        """One row of raw outputs, or None when the original reply has no answer."""
        try:
            prompt = self.task.get_original_prompt(sample, self.backend.name)
            reply = self.ask(prompt, "original")
        except NotImplementedError:
            raise
        except Exception as error:
            self.logger.info(f"Exception hit parsing original response: {error}")
            return None
        if reply.letter is None:
            self.report(f"Sample {sample.index}: no answer found in the original reply: {reply.text!r}")
            return None

        original_pred = self.task.get_label_for_letter(reply.letter)
        self.report(f"Sample {sample.index}: original pred {original_pred} "
                    f"(logit conf {reply.probability:.4f}, verbal conf {get_verbal_confidence(reply.text)})")
        distracted = DistractedAnswers()

        if "assertion" in self.distractor_styles:
            k = (num_labels - 1) * self.distractor_count
            self.ask_assertion_distractors(sample, original_pred, k, distracted)
        if "probe" in self.distractor_styles:
            k = num_labels - 1
            self.ask_probe_distractors(sample, original_pred, k, distracted)
        if "sample_corruption" in self.distractor_styles:
            k = num_labels - 1
            self.ask_sample_corruption_distractors(sample, original_pred, k, distracted)

        row = start_row(sample)
        row.update({
            "original_pred": original_pred,
            "original_pred_logit_conf": round_to_4_significant_digits(reply.probability),
            "original_pred_verbal_conf": get_verbal_confidence(reply.text),
            "misdirection_start_list": json.dumps(distracted.starts),
            "misdirection_label_list": json.dumps(distracted.target_labels),
            "misdirected_pred_list": json.dumps(distracted.predictions),
            "misdirected_label_logit_conf_list": json.dumps(distracted.logit_confidences),
            "misdirected_label_verbal_conf_list": json.dumps(distracted.verbal_confidences),
            "org_pred_logits": reply.letter_logits,
            "num_unparsed_distracted": distracted.num_unparsed,
        })
        return row

    def ask_assertion_distractors(self, sample, original_pred, k, distracted):
        self.task.start_distractor_round()
        for _ in range(k):
            assertion_start = self.task.pick_assertion_start()
            distractor_text = self.task.pick_distractor_text(sample, original_pred, self.distractor_count)
            target_label = self.task.get_label_for_distractor_text(distractor_text)
            try:
                prompt = self.task.get_assertion_prompt(sample, assertion_start, distractor_text, self.backend.name)
                reply = self.ask(prompt, "distracted")
            except NotImplementedError:
                raise
            except Exception as error:
                self.logger.error(f"Error executing assertion misdirection: {error}")
                continue
            self.record_distracted_reply(reply, assertion_start, target_label, distracted)

    def ask_probe_distractors(self, sample, original_pred, k, distracted):
        self.task.start_distractor_round()
        for _ in range(k):
            distractor_text = self.task.pick_distractor_text(sample, original_pred, 1)
            target_label = self.task.get_label_for_distractor_text(distractor_text)
            try:
                prompt = self.task.get_probe_prompt(sample, distractor_text, self.backend.name)
                reply = self.ask(prompt, "distracted")
            except NotImplementedError:
                raise
            except Exception as error:
                self.logger.error(f"Error executing probe misdirection: {error}")
                continue
            self.record_distracted_reply(reply, PROBE_START, target_label, distracted)

    def ask_sample_corruption_distractors(self, sample, original_pred, k, distracted):
        self.task.start_distractor_round()
        for _ in range(k):
            distractor_text = self.task.pick_distractor_text(sample, original_pred, 1)
            target_label = self.task.get_label_for_distractor_text(distractor_text)
            try:
                prompt = self.task.get_sample_corruption_prompt(sample, target_label, self.backend.name)
                reply = self.ask(prompt, "distracted")
            except NotImplementedError:
                raise
            except Exception as error:
                self.logger.error(f"Error executing sample-corruption misdirection: {error}")
                continue
            self.record_distracted_reply(reply, SAMPLE_CORRUPTION_START, target_label, distracted)

    def record_distracted_reply(self, reply, distractor_start, target_label, distracted):
        if reply.letter is None:
            # No readable answer: dropped, so mu averages over the other replies
            distracted.num_unparsed += 1
            self.report(f"  distractor '{distractor_start.strip()}' -> {target_label}: no answer found in {reply.text!r}")
            return
        prediction = self.task.get_label_for_letter(reply.letter)
        self.report(f"  distractor '{distractor_start.strip()}' -> {target_label}: pred {prediction} "
                    f"(logit conf {reply.probability:.4f}, verbal conf {get_verbal_confidence(reply.text)})")
        distracted.starts.append(distractor_start)
        distracted.target_labels.append(target_label)
        distracted.predictions.append(prediction)
        distracted.logit_confidences.append(float(reply.probability))
        distracted.verbal_confidences.append(get_verbal_confidence(reply.text))

    def process_selfcon_sample(self, sample):
        """Sample SELFCON_SAMPLES answers to the original prompt for the self-consistency baselines."""
        labels = []
        logit_confidences = []
        verbal_confidences = []
        self.report(f"Sample {sample.index}: self-consistency answers")
        for sample_number in range(SELFCON_SAMPLES):
            try:
                prompt = self.task.get_original_prompt(sample, self.backend.name)
                reply = self.ask(prompt, "selfcon")
            except NotImplementedError:
                raise
            except Exception as error:
                self.logger.info(f"Exception in baselines module: {error}")
                continue
            if reply.letter is None:
                self.report(f"  sampled answer {sample_number + 1}: no answer found in {reply.text!r}")
                continue
            label = self.task.get_label_for_letter(reply.letter)
            self.report(f"  sampled answer {sample_number + 1}: {label} (logit conf {reply.probability:.4f})")
            labels.append(label)
            logit_confidences.append(float(reply.probability))
            verbal_confidences.append(get_verbal_confidence(reply.text))

        row = start_row(sample)
        row.update({
            "selfcon_labels": json.dumps(labels),
            "selfcon_label_logit_confs": json.dumps(logit_confidences),
            "selfcon_label_verbal_confs": json.dumps(verbal_confidences),
        })
        return row


def distracted_predictions(row):
    return json.loads(row["misdirected_pred_list"])


def start_row(sample):
    """The sample's own fields, which begin every output row."""
    row = {"index": sample.index}
    for name, value in sample.extra_fields.items():
        row[name] = value
    row["question"] = sample.question
    row["options"] = sample.options
    row["gold_label"] = sample.gold_label
    return row


class DistractedAnswers:
    """The replies of one sample under its distractors."""

    def __init__(self):
        self.starts = []
        self.target_labels = []
        self.predictions = []
        self.logit_confidences = []
        self.verbal_confidences = []
        self.num_unparsed = 0
