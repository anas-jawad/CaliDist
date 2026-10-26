"""
Compute CaliDist calibration and metrics from saved model outputs.

Reads the dev and test output files written by app.py, fits the min-max bounds
of lambda and the sigmoid parameters alpha and beta on dev, applies them to
test, and reports ECE, Brier score and AUROC before and after calibration.
No model is loaded.

Examples:
    python scripts/evaluate.py --task mnli --model_name llama --distractor assertion
    python scripts/evaluate.py --task mscinli --model_name llama --distractor assertion --fit_task ppdb
    python scripts/evaluate.py --task mnli --model_name qwen --distractor probe --confidence verbal --baselines
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

# Allow running this script without installing the package
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from calidist.evaluation import calidist, load, metrics, self_consistency, temperature_scaling  # noqa: E402

TASKS = ["mscinli", "mnli", "cnli", "hellaswag", "csqa", "aqua", "qqp", "ppdb", "yahoo", "gsm8k"]


def parse_arguments():
    parser = argparse.ArgumentParser(description="Evaluate CaliDist calibration from saved outputs.")
    parser.add_argument("--task", required=True, choices=TASKS, help="Task to report results on (test split).")
    parser.add_argument("--model_name", required=True, help="Model name used when running app.py, e.g. llama.")
    parser.add_argument("--distractor", required=True, choices=load.DISTRACTORS,
                        help="Distractor style of the run.")
    parser.add_argument("--confidence", default="logit", choices=["logit", "verbal"],
                        help="Use token-probability (logit) or stated (verbal) confidence.")
    parser.add_argument("--fit_task", default=None, choices=TASKS,
                        help="Fit lambda bounds, alpha and beta on this task's dev split instead (out-of-domain).")
    parser.add_argument("--baselines", action="store_true",
                        help="Also report temperature scaling and the self-consistency baselines.")
    parser.add_argument("--outputs_dir", default=os.path.join(REPO_ROOT, "outputs"),
                        help="Folder app.py wrote its outputs to (files from older versions of app.py, "
                             "for example under results/, are found too).")
    parser.add_argument("--results_dir", default=os.path.join(REPO_ROOT, "results", "evaluation"),
                        help="Folder to write the evaluation results to.")
    return parser.parse_args()


def compute_raw_lambdas(df, confidence_type):
    """mu, delta and raw lambda for every sample."""
    mu_list = []
    delta_list = []
    raw_lambda_list = []
    for i in range(len(df)):
        row = df.iloc[i]
        original_conf = load.get_original_confidence(row, confidence_type)
        distracted_preds, distracted_confs = load.get_distracted_answers(row, confidence_type)

        mu = calidist.get_mu(row["original_pred"], distracted_preds, distracted_confs)
        delta = calidist.get_delta(original_conf, distracted_confs)
        raw_lambda = calidist.get_raw_lambda(mu, delta)

        mu_list.append(mu)
        delta_list.append(delta)
        raw_lambda_list.append(raw_lambda)
    return mu_list, delta_list, raw_lambda_list


def get_original_confidences(df, confidence_type):
    confidences = []
    for i in range(len(df)):
        confidences.append(load.get_original_confidence(df.iloc[i], confidence_type))
    return np.array(confidences, dtype=float)


def evaluate_temperature_scaling(task, fit_task, df_dev, df_test):
    """Fit a temperature on dev logits and score the test confidences."""
    logits_dev = []
    gold_indices_dev = []
    for i in range(len(df_dev)):
        logits_dev.append(load.parse_list(df_dev.at[i, "org_pred_logits"]))
        gold_indices_dev.append(temperature_scaling.gold_label_to_index(fit_task, df_dev.at[i, "gold_label"]))

    logits_test = []
    for i in range(len(df_test)):
        logits_test.append(load.parse_list(df_test.at[i, "org_pred_logits"]))

    temperature = temperature_scaling.fit_temperature(logits_dev, gold_indices_dev)
    confidences = temperature_scaling.scaled_confidences(logits_test, temperature)
    result = metrics.get_all_metrics(confidences, df_test["is_correct"].values)
    result["temperature"] = temperature
    return result


def evaluate_self_consistency(outputs_dir, task, model_name):
    """Consistency, Entropy and FSD from the --selfcon_baselines output file, or None if it is missing."""
    path = load.get_selfcon_output_path(outputs_dir, task, model_name)
    if not os.path.exists(path):
        print(f"Skipping self-consistency baselines: {path} not found")
        return None

    df = load.read_output_file(path)
    consistency_confs = []
    entropy_confs = []
    fsd_confs = []
    correct = []
    for i in range(len(df)):
        labels = load.parse_list(df.at[i, "selfcon_labels"])
        kept_labels = []
        for label in labels:
            if not load.is_unparsed(label):
                kept_labels.append(label)
        if len(kept_labels) == 0:
            continue
        majority_label, majority_share = self_consistency.consistency_confidence(kept_labels)
        consistency_confs.append(majority_share)
        entropy_confs.append(self_consistency.entropy_confidence(kept_labels))
        fsd_confs.append(self_consistency.fsd_confidence(kept_labels))
        correct.append(load.is_correct(majority_label, df.at[i, "gold_label"]))

    return {
        "consistency": metrics.get_all_metrics(consistency_confs, correct),
        "entropy": metrics.get_all_metrics(entropy_confs, correct),
        "fsd": metrics.get_all_metrics(fsd_confs, correct),
        "num_samples": len(correct),
    }


def print_metrics_table(rows):
    print()
    print(f"{'Method':<24}{'ECE x100':>10}{'Brier x100':>12}{'AUROC x100':>12}")
    for name, values in rows:
        print(f"{name:<24}{values['ece'] * 100:>10.2f}{values['brier'] * 100:>12.2f}{values['auroc'] * 100:>12.2f}")
    print()


def main():
    args = parse_arguments()
    fit_task = args.fit_task if args.fit_task else args.task

    # 1. Load dev (for fitting) and test (for reporting), dropping samples with no parsed distracted answer
    dev_path = load.get_output_path(args.outputs_dir, fit_task, args.model_name, args.distractor, "dev")
    test_path = load.get_output_path(args.outputs_dir, args.task, args.model_name, args.distractor, "test")
    print(f"Dev file:  {dev_path}")
    print(f"Test file: {test_path}")
    df_dev = load.clean_outputs(load.read_output_file(dev_path), args.confidence)
    df_test = load.clean_outputs(load.read_output_file(test_path), args.confidence)

    # 2. mu, delta and raw lambda for each sample
    mu_dev, delta_dev, raw_lambda_dev = compute_raw_lambdas(df_dev, args.confidence)
    mu_test, delta_test, raw_lambda_test = compute_raw_lambdas(df_test, args.confidence)

    # 3. Normalize lambda to [0, 10] with the dev min and max (test is not clipped)
    lambda_min, lambda_max = calidist.get_lambda_bounds(raw_lambda_dev)
    lambda_dev = calidist.normalize_lambdas(raw_lambda_dev, lambda_min, lambda_max)
    lambda_test = calidist.normalize_lambdas(raw_lambda_test, lambda_min, lambda_max)

    # 4. Fit alpha and beta on dev
    original_conf_dev = get_original_confidences(df_dev, args.confidence)
    alpha, beta, dev_brier = calidist.find_alpha_beta(lambda_dev, original_conf_dev, df_dev["is_correct"].values)
    print(f"alpha = {alpha:.4f}, beta = {beta:.4f} (dev Brier {dev_brier:.4f})")

    # 5. Calibrate test and compute metrics
    original_conf_test = get_original_confidences(df_test, args.confidence)
    calibrated_test = calidist.calibrate(original_conf_test, lambda_test, alpha, beta)
    is_correct_test = df_test["is_correct"].values

    results = {
        "task": args.task,
        "fit_task": fit_task,
        "model_name": args.model_name,
        "distractor": args.distractor,
        "confidence": args.confidence,
        "num_dev_samples": len(df_dev),
        "num_test_samples": len(df_test),
        "accuracy": float(np.mean(is_correct_test)),
        "alpha": alpha,
        "beta": beta,
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "vanilla": metrics.get_all_metrics(original_conf_test, is_correct_test),
        "calidist": metrics.get_all_metrics(calibrated_test, is_correct_test),
    }

    table_rows = [
        ("Vanilla", results["vanilla"]),
        ("CaliDist", results["calidist"]),
    ]

    # 6. Optional baselines
    if args.baselines:
        if args.confidence == "logit":
            results["temperature_scaling"] = evaluate_temperature_scaling(args.task, fit_task, df_dev, df_test)
            table_rows.append(("Temperature scaling", results["temperature_scaling"]))
        selfcon_results = evaluate_self_consistency(args.outputs_dir, args.task, args.model_name)
        if selfcon_results is not None:
            results["self_consistency"] = selfcon_results
            table_rows.append(("Consistency", selfcon_results["consistency"]))
            table_rows.append(("Entropy", selfcon_results["entropy"]))
            table_rows.append(("FSD", selfcon_results["fsd"]))

    print_metrics_table(table_rows)

    # 7. Save a summary and the per-sample values
    os.makedirs(args.results_dir, exist_ok=True)
    run_name = f"{args.task}_{args.model_name}_{args.distractor}_{args.confidence}"
    if args.fit_task:
        run_name = run_name + f"_fit-{args.fit_task}"

    summary_path = os.path.join(args.results_dir, run_name + ".json")
    with open(summary_path, "w") as summary_file:
        json.dump(results, summary_file, indent=2)

    per_sample = pd.DataFrame({
        "index": df_test["index"] if "index" in df_test.columns else range(len(df_test)),
        "gold_label": df_test["gold_label"],
        "original_pred": df_test["original_pred"],
        "is_correct": is_correct_test,
        "original_conf": original_conf_test,
        "mu": mu_test,
        "delta": delta_test,
        "raw_lambda": raw_lambda_test,
        "lambda": lambda_test,
        "calibrated_conf": calibrated_test,
    })
    per_sample_path = os.path.join(args.results_dir, run_name + "_per_sample.csv")
    per_sample.to_csv(per_sample_path, index=False)

    print(f"Saved {summary_path}")
    print(f"Saved {per_sample_path}")


if __name__ == "__main__":
    main()
