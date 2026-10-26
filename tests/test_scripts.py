"""scripts/check_data.py and scripts/make_tables.py on small files."""
import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_script(name, *arguments):
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.path.join(REPO_ROOT, "src")
    command = [sys.executable, os.path.join(REPO_ROOT, "scripts", name)] + list(arguments)
    return subprocess.run(command, capture_output=True, text=True, env=environment)


def test_check_data_reports_missing_and_changed_files(tmp_path):
    (tmp_path / "mnli_dev.tsv").write_text("pairID\tsentence1\tsentence2\tgold_label\n1\ta\tb\tneutral\n")
    (tmp_path / "mnli.tsv").write_text("pairID\tsentence1\tsentence2\tgold_label\n2\tc\td\tentailment\n")

    result = run_script("check_data.py", "--datasets_dir", str(tmp_path), "--write_checksums")
    assert result.returncode == 0, result.stderr
    checksums = json.loads((tmp_path / "checksums.json").read_text())
    assert sorted(checksums.keys()) == ["mnli.tsv", "mnli_dev.tsv"]

    result = run_script("check_data.py", "--datasets_dir", str(tmp_path))
    assert result.returncode == 1  # the other tasks' files are missing
    assert "mnli       dev         1       1  ok" in result.stdout

    (tmp_path / "mnli.tsv").write_text("pairID\tsentence1\tsentence2\tgold_label\n3\te\tf\tneutral\n")
    result = run_script("check_data.py", "--datasets_dir", str(tmp_path))
    assert "mnli.tsv differs from datasets/checksums.json" in result.stdout


def make_summary(task, model_name, ece):
    metrics = {"ece": ece, "brier": 0.2, "auroc": 0.7}
    return {
        "task": task, "fit_task": task, "model_name": model_name, "distractor": "assertion",
        "confidence": "logit", "accuracy": 0.8, "vanilla": metrics,
        "calidist": {"ece": ece / 2, "brier": 0.15, "auroc": 0.75},
    }


def test_make_tables_writes_csv_and_markdown(tmp_path):
    results_dir = tmp_path / "evaluation"
    results_dir.mkdir()
    for task, model_name, ece in [("mnli", "llama", 0.2), ("csqa", "qwen", 0.1)]:
        summary = make_summary(task, model_name, ece)
        (results_dir / f"{task}_{model_name}_assertion_logit.json").write_text(json.dumps(summary))

    tables_dir = tmp_path / "tables"
    result = run_script("make_tables.py", "--results_dir", str(results_dir), "--tables_dir", str(tables_dir))
    assert result.returncode == 0, result.stderr

    table = (tables_dir / "ece_assertion_logit.md").read_text()
    assert "| Task | Model | Vanilla | CaliDist |" in table
    assert "| mnli | llama | 20.00 | 10.00 |" in table
    assert (tables_dir / "all_results.csv").exists()
