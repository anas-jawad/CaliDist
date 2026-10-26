"""
Check the shipped dataset splits before running anything.

For every task it checks that the dev and test files exist, that the task
can read their columns, how many rows a run will use, and that each file's
SHA-256 matches datasets/checksums.json (so a changed file is noticed).

Examples:
    python scripts/check_data.py
    python scripts/check_data.py --write_checksums   # record the current files
"""
import argparse
import hashlib
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from calidist.config import TASKS  # noqa: E402
from calidist.data import apply_sample_size, get_split_path, read_dataset_file  # noqa: E402


def parse_arguments():
    parser = argparse.ArgumentParser(description="Check the dataset splits.")
    parser.add_argument("--datasets_dir", default=os.path.join(REPO_ROOT, "datasets"))
    parser.add_argument("--write_checksums", action="store_true",
                        help="Write datasets/checksums.json from the files as they are now.")
    return parser.parse_args()


def get_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as data_file:
        while True:
            chunk = data_file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def check_split(datasets_dir, task_name, split, expected_checksums):
    """A list of problems (empty when the split is fine) and the row counts."""
    problems = []
    path = get_split_path(datasets_dir, task_name, split)
    relative_path = os.path.relpath(path, datasets_dir)
    if not os.path.exists(path):
        return [f"missing file {relative_path}"], None, None

    df_data = read_dataset_file(path, task_name)
    task = TASKS[task_name]["task_class"]()
    try:
        task.read_sample(df_data, 0)
    except KeyError as error:
        problems.append(f"{relative_path} has no column {error}")

    expected = expected_checksums.get(relative_path)
    if expected is not None and expected != get_sha256(path):
        problems.append(f"{relative_path} differs from datasets/checksums.json")
    if expected is None:
        problems.append(f"{relative_path} has no checksum in datasets/checksums.json")

    rows_used = len(apply_sample_size(df_data, task_name, split))
    return problems, len(df_data), rows_used


def main():
    args = parse_arguments()
    checksums_path = os.path.join(args.datasets_dir, "checksums.json")

    if args.write_checksums:
        checksums = {}
        for task_name in TASKS:
            for split in ["dev", "test"]:
                path = get_split_path(args.datasets_dir, task_name, split)
                if os.path.exists(path):
                    checksums[os.path.relpath(path, args.datasets_dir)] = get_sha256(path)
        with open(checksums_path, "w") as checksums_file:
            json.dump(checksums, checksums_file, indent=2, sort_keys=True)
        print(f"Saved {checksums_path} ({len(checksums)} files)")
        return

    expected_checksums = {}
    if os.path.exists(checksums_path):
        with open(checksums_path) as checksums_file:
            expected_checksums = json.load(checksums_file)

    all_problems = []
    print(f"{'Task':<10} {'Split':<5} {'Rows':>7} {'Used':>7}  Status")
    for task_name in TASKS:
        for split in ["dev", "test"]:
            problems, num_rows, rows_used = check_split(args.datasets_dir, task_name, split, expected_checksums)
            status = "ok"
            if problems:
                status = "; ".join(problems)
                all_problems.extend(problems)
            num_rows_text = "-" if num_rows is None else str(num_rows)
            rows_used_text = "-" if rows_used is None else str(rows_used)
            print(f"{task_name:<10} {split:<5} {num_rows_text:>7} {rows_used_text:>7}  {status}")

    if all_problems:
        print(f"\n{len(all_problems)} problem(s) found.")
        sys.exit(1)
    print("\nAll dataset files are present and unchanged.")


if __name__ == "__main__":
    main()
