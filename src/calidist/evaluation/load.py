"""Find, read and clean the output files written by the inference code."""
import json
import os

import pandas as pd

# Labels a task file writes when it could not read an answer from the model's reply
UNPARSED_LABELS = ["", "99", "None", "nan"]

# app.py writes Yahoo Answers results under "yahoo_answers" instead of "yahoo"
TASK_FOLDER_NAMES = {"yahoo": "yahoo_answers"}

# How each --distractor value appears in output file names
DISTRACTOR_FILE_NAMES = {
    "assertion": "assertion_",
    "probe": "probe_",
    "sample_corruption": "sample_corruption_",
    "all": "assertion_probe_sample_corruption_",
}


def get_output_path(outputs_dir, task, model_name, distractor, split, temp_scale=False):
    """
    Path of one output file as app.py names it, for example
    results/mnli/llama/output_llama_mnli_assertion__dev.json
    """
    task_folder = TASK_FOLDER_NAMES.get(task, task)
    distractor_part = DISTRACTOR_FILE_NAMES[distractor]
    if temp_scale:
        distractor_part = distractor_part + "temp_scale_"
    file_name = f"output_{model_name}_{task}_{distractor_part}_{split}.json"
    return os.path.join(outputs_dir, task_folder, model_name, file_name)


def get_selfcon_output_path(outputs_dir, task, model_name):
    """Path of the self-consistency baseline file written with --selfcon_baselines."""
    task_folder = TASK_FOLDER_NAMES.get(task, task)
    file_name = f"output_{model_name}_{task}_self_consistency.json"
    return os.path.join(outputs_dir, task_folder, model_name, "baselines", file_name)


def read_output_file(path):
    """Read a JSON-lines output file into a DataFrame."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Output file not found: {path}")
    return pd.read_json(path, lines=True)


def parse_list(value):
    """
    List columns are stored as JSON text (for example '["a", "b"]').
    Older files may already hold a real list. Returns a Python list.
    """
    if isinstance(value, list):
        return value
    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []
    text = str(value).strip()
    if text == "":
        return []
    return json.loads(text)


def is_unparsed(label):
    """True when the model's distracted reply had no readable label."""
    if label is None:
        return True
    return str(label).strip() in UNPARSED_LABELS


def get_distracted_answers(row, confidence_type):
    """
    The distracted predictions of one sample and their confidences, with
    unparsed answers dropped (so mu and delta average over the rest).
    confidence_type is "logit" or "verbal".
    """
    predictions = parse_list(row["misdirected_pred_list"])
    if confidence_type == "verbal":
        confidences = parse_list(row["misdirected_label_verbal_conf_list"])
    else:
        confidences = parse_list(row["misdirected_label_logit_conf_list"])

    kept_predictions = []
    kept_confidences = []
    for i in range(len(predictions)):
        if i >= len(confidences):
            break
        if is_unparsed(predictions[i]):
            continue
        kept_predictions.append(predictions[i])
        kept_confidences.append(float(confidences[i]))
    return kept_predictions, kept_confidences


def get_original_confidence(row, confidence_type):
    """Confidence of the original (undistracted) prediction."""
    if confidence_type == "verbal":
        return float(row["original_pred_verbal_conf"])
    return float(row["original_pred_logit_conf"])


def is_correct(predicted_label, gold_label):
    """A prediction is correct when it matches the gold label, compared as text."""
    if str(predicted_label) == str(gold_label):
        return 1
    return 0


def clean_outputs(df, confidence_type="logit", verbose=True):
    """
    Keep only samples with at least one parsed distracted answer, and add
    an is_correct column. Prints how many samples were dropped.
    """
    keep_rows = []
    for i in range(len(df)):
        row = df.iloc[i]
        predictions, confidences = get_distracted_answers(row, confidence_type)
        if len(predictions) > 0:
            keep_rows.append(i)

    cleaned = df.iloc[keep_rows].reset_index(drop=True)

    correct_list = []
    for i in range(len(cleaned)):
        correct_list.append(is_correct(cleaned.at[i, "original_pred"], cleaned.at[i, "gold_label"]))
    cleaned["is_correct"] = correct_list

    if verbose:
        dropped = len(df) - len(cleaned)
        print(f"Kept {len(cleaned)} of {len(df)} samples ({dropped} had no parsed distracted answer)")
    return cleaned
