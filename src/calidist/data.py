"""Reading the dataset splits listed in calidist.config."""
import os

import pandas as pd

from calidist.config import SAMPLE_SEED, TASKS


def get_split_path(datasets_dir, task_name, split):
    """Path of a task's dev or test file."""
    task_config = TASKS[task_name]
    if split == "dev":
        file_name = task_config["dev_file"]
    else:
        file_name = task_config["test_file"]
    return os.path.join(datasets_dir, file_name)


def read_dataset_file(path, task_name):
    task_config = TASKS[task_name]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if task_config["file_format"] == "jsonl":
        return pd.read_json(path, lines=True)
    return pd.read_csv(path, sep=task_config["separator"], index_col=None)


def apply_sample_size(df_data, task_name, split):
    """Take the fixed subsample listed in config.TASKS, if there is one."""
    sample_sizes = TASKS[task_name].get("sample_size", {})
    if split not in sample_sizes:
        return df_data
    sample_size = sample_sizes[split]

    if task_name == "cnli":
        # The same number of samples from each label
        task_class = TASKS[task_name]["task_class"]
        label_column = task_class.gold_column
        per_label = sample_size // df_data[label_column].nunique()
        parts = []
        for _, group in df_data.groupby(label_column):
            parts.append(group.sample(min(len(group), per_label), random_state=SAMPLE_SEED))
        return pd.concat(parts).reset_index(drop=True)

    return df_data.sample(n=min(len(df_data), sample_size), random_state=SAMPLE_SEED).reset_index(drop=True)


def load_split(datasets_dir, task_name, split, input_path=None):
    """
    The rows a run uses: the task's dev or test file (or input_path when
    given), with the fixed subsample applied.
    """
    if input_path is None:
        input_path = get_split_path(datasets_dir, task_name, split)
    df_data = read_dataset_file(input_path, task_name)
    return apply_sample_size(df_data, task_name, split)
