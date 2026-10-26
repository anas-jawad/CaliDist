"""
Gather the summaries written by scripts/evaluate.py into tables.

Writes results/tables/all_results.csv (one row per run and method) and, for
each metric, a Markdown table with one row per task and model and one column
per method. Values are x100, as in the paper.

Example:
    python scripts/make_tables.py
    python scripts/make_tables.py --distractor assertion --confidence logit
"""
import argparse
import glob
import json
import os

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Methods in the order the tables show them: (summary key, column name)
METHODS = [
    ("vanilla", "Vanilla"),
    ("temperature_scaling", "Temperature scaling"),
    ("consistency", "Consistency"),
    ("entropy", "Entropy"),
    ("fsd", "FSD"),
    ("calidist", "CaliDist"),
]
METRICS = [("ece", "ECE"), ("brier", "Brier"), ("auroc", "AUROC")]


def parse_arguments():
    parser = argparse.ArgumentParser(description="Gather evaluate.py results into tables.")
    parser.add_argument("--results_dir", default=os.path.join(REPO_ROOT, "results", "evaluation"),
                        help="Folder evaluate.py wrote its summaries to.")
    parser.add_argument("--tables_dir", default=os.path.join(REPO_ROOT, "results", "tables"),
                        help="Folder to write the tables to.")
    parser.add_argument("--distractor", default=None, help="Only runs with this distractor.")
    parser.add_argument("--confidence", default=None, choices=["logit", "verbal"],
                        help="Only runs with this confidence type.")
    return parser.parse_args()


def get_method_metrics(summary, method_key):
    """The metrics of one method in a summary, or None when the run did not compute it."""
    if method_key in ["consistency", "entropy", "fsd"]:
        if "self_consistency" not in summary:
            return None
        return summary["self_consistency"][method_key]
    if method_key not in summary:
        return None
    return summary[method_key]


def read_summaries(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path) as summary_file:
            summary = json.load(summary_file)
        if "calidist" not in summary:
            continue
        for method_key, method_name in METHODS:
            method_metrics = get_method_metrics(summary, method_key)
            if method_metrics is None:
                continue
            row = {
                "task": summary["task"],
                "fit_task": summary["fit_task"],
                "model_name": summary["model_name"],
                "distractor": summary["distractor"],
                "confidence": summary["confidence"],
                "accuracy": round(summary["accuracy"] * 100, 2),
                "method": method_name,
            }
            for metric_key, metric_name in METRICS:
                row[metric_name] = round(method_metrics[metric_key] * 100, 2)
            rows.append(row)
    return pd.DataFrame(rows)


def make_markdown_table(df_results, metric_name):
    """Rows: task / model (/ fit task); columns: methods."""
    lines = []
    method_names = []
    for _, method_name in METHODS:
        if method_name in df_results["method"].values:
            method_names.append(method_name)
    lines.append("| Task | Model | " + " | ".join(method_names) + " |")
    lines.append("|---|---|" + "---|" * len(method_names))

    groups = df_results.groupby(["task", "fit_task", "model_name"], sort=True)
    for (task, fit_task, model_name), group in groups:
        task_label = task
        if fit_task != task:
            task_label = f"{task} (fit on {fit_task})"
        cells = []
        for method_name in method_names:
            method_rows = group[group["method"] == method_name]
            if len(method_rows) == 0:
                cells.append("")
            else:
                cells.append(f"{method_rows.iloc[0][metric_name]:.2f}")
        lines.append(f"| {task_label} | {model_name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    args = parse_arguments()
    df_results = read_summaries(args.results_dir)
    if len(df_results) == 0:
        raise SystemExit(f"No evaluate.py summaries found in {args.results_dir}")
    if args.distractor is not None:
        df_results = df_results[df_results["distractor"] == args.distractor]
    if args.confidence is not None:
        df_results = df_results[df_results["confidence"] == args.confidence]

    os.makedirs(args.tables_dir, exist_ok=True)
    csv_path = os.path.join(args.tables_dir, "all_results.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")

    # One set of tables per distractor and confidence type
    for (distractor, confidence), df_setting in df_results.groupby(["distractor", "confidence"]):
        for _, metric_name in METRICS:
            table = make_markdown_table(df_setting, metric_name)
            table_path = os.path.join(args.tables_dir, f"{metric_name.lower()}_{distractor}_{confidence}.md")
            with open(table_path, "w") as table_file:
                table_file.write(f"# {metric_name} x100 ({distractor} distractors, {confidence} confidence)\n\n")
                table_file.write(table + "\n")
            print(f"Saved {table_path}")


if __name__ == "__main__":
    main()
