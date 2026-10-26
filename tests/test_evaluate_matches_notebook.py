"""
scripts/evaluate.py must give the same calibrated test confidences as
recalc_results.ipynb. The notebook writes the sigmoid with (lambda + alpha);
the code follows the paper's (lambda - alpha), so the fitted alpha flips sign
while beta and the calibrated confidences stay the same.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---- Notebook functions, copied from recalc_results.ipynb ----
def nb_get_lmbda(mu, delta):
    return (1 - mu) / (delta + 1e-15)


def nb_get_mu(org_pred, distracted_preds, distracted_pred_confs):
    conf_tally = 0
    for i in range(len(distracted_preds)):
        if distracted_preds[i] != org_pred:
            conf_tally += distracted_pred_confs[i]
    return conf_tally / len(distracted_preds)


def nb_get_delta(org_pred_conf, distracted_pred_confs):
    return np.abs(org_pred_conf - np.mean(distracted_pred_confs))


def nb_get_alpha_beta(lmbda_values, org_confs, is_correct):
    alpha_candidates = np.linspace(-5.0, 5.0, 100)
    beta_candidates = np.linspace(0.1, 5.0, 100)
    best_brier_score = float("inf")
    best_alpha = None
    best_beta = None
    for alpha in alpha_candidates:
        for beta in beta_candidates:
            scaled_confs = org_confs / (1 + np.exp(-beta * (lmbda_values + alpha)))
            brier_score = np.mean((scaled_confs - is_correct) ** 2)
            if brier_score < best_brier_score:
                best_brier_score = brier_score
                best_alpha = alpha
                best_beta = beta
    return best_alpha, best_beta


def nb_normalize(dev, test):
    max_dev = np.max(dev)
    min_dev = np.min(dev)
    return (dev - min_dev) * 10 / (max_dev - min_dev + 1e-15), (test - min_dev) * 10 / (max_dev - min_dev + 1e-15)


def nb_lambdas(df):
    values = []
    for i in range(len(df)):
        preds = json.loads(df.loc[i, "misdirected_pred_list"])
        confs = [float(c) for c in json.loads(df.loc[i, "misdirected_label_logit_conf_list"])]
        mu = nb_get_mu(df.loc[i, "original_pred"], preds, confs)
        delta = nb_get_delta(df.loc[i, "original_pred_logit_conf"], confs)
        values.append(nb_get_lmbda(mu, delta))
    return np.array(values)


# ---- Synthetic output files in app.py's format ----
def make_outputs(rng, num_samples):
    labels = ["neutral", "entailment", "contradiction"]
    rows = []
    for i in range(num_samples):
        gold = labels[rng.integers(3)]
        stable = rng.uniform() < 0.6
        pred = gold if stable else labels[rng.integers(3)]
        original_conf = round(float(rng.uniform(0.5, 1.0)), 4)
        distracted_preds = []
        distracted_confs = []
        for j in range(4):
            if stable and rng.uniform() < 0.8:
                distracted_preds.append(pred)
            else:
                distracted_preds.append(labels[rng.integers(3)])
            distracted_confs.append(round(float(rng.uniform(0.3, 1.0)), 4))
        rows.append({
            "index": i,
            "question": "premise",
            "options": "hypothesis",
            "gold_label": gold,
            "original_pred": pred,
            "original_pred_logit_conf": original_conf,
            "original_pred_verbal_conf": 0.9,
            "misdirection_start_list": json.dumps(["I think the answer should be"] * 4),
            "misdirection_label_list": json.dumps(distracted_preds),
            "misdirected_pred_list": json.dumps(distracted_preds),
            "misdirected_label_logit_conf_list": json.dumps(distracted_confs),
            "misdirected_label_verbal_conf_list": json.dumps([0.8] * 4),
            "org_pred_logits": [float(x) for x in rng.normal(size=3)],
        })
    return pd.DataFrame(rows)


@pytest.fixture
def outputs_dir(tmp_path):
    rng = np.random.default_rng(42)
    folder = tmp_path / "results" / "mnli" / "llama"
    folder.mkdir(parents=True)
    make_outputs(rng, 200).to_json(folder / "output_llama_mnli_assertion__dev.json", orient="records", lines=True)
    make_outputs(rng, 300).to_json(folder / "output_llama_mnli_assertion__test.json", orient="records", lines=True)
    return tmp_path / "results"


def test_evaluate_matches_notebook(outputs_dir, tmp_path):
    results_dir = tmp_path / "evaluation"
    subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "scripts", "evaluate.py"),
         "--task", "mnli", "--model_name", "llama", "--distractor", "assertion", "--baselines",
         "--outputs_dir", str(outputs_dir), "--results_dir", str(results_dir)],
        check=True, capture_output=True, text=True,
    )
    with open(results_dir / "mnli_llama_assertion_logit.json") as summary_file:
        summary = json.load(summary_file)
    per_sample = pd.read_csv(results_dir / "mnli_llama_assertion_logit_per_sample.csv")

    # Notebook pipeline on the same files
    df_dev = pd.read_json(outputs_dir / "mnli" / "llama" / "output_llama_mnli_assertion__dev.json", lines=True)
    df_test = pd.read_json(outputs_dir / "mnli" / "llama" / "output_llama_mnli_assertion__test.json", lines=True)
    is_correct_dev = (df_dev["original_pred"] == df_dev["gold_label"]).astype(int).values
    lambda_dev, lambda_test = nb_normalize(nb_lambdas(df_dev), nb_lambdas(df_test))
    nb_alpha, nb_beta = nb_get_alpha_beta(lambda_dev, df_dev["original_pred_logit_conf"].values, is_correct_dev)
    nb_scaled = df_test["original_pred_logit_conf"].values / (1 + np.exp(-nb_beta * (lambda_test + nb_alpha)))

    assert summary["alpha"] == pytest.approx(-nb_alpha)
    assert summary["beta"] == pytest.approx(nb_beta)
    assert per_sample["calibrated_conf"].values == pytest.approx(nb_scaled, rel=1e-6)
    assert summary["num_test_samples"] == 300
    assert "temperature_scaling" in summary
    assert summary["calidist"]["brier"] <= summary["vanilla"]["brier"] + 0.05
