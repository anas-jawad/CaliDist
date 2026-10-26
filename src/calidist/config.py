"""
Settings shared by app.py and the scripts: the tasks and their dataset
files, the models, and the distractor styles.
"""
from calidist.tasks.aqua import AquaTask
from calidist.tasks.cnli import CnliTask
from calidist.tasks.csqa import CsqaTask
from calidist.tasks.gsm8k import Gsm8kTask
from calidist.tasks.hellaswag import HellaswagTask
from calidist.tasks.mnli import MnliTask
from calidist.tasks.mscinli import MsciNliTask
from calidist.tasks.qqp import QqpTask
from calidist.tasks.yahoo import YahooTask

# Seed for the fixed subsamples below (pandas random_state)
SAMPLE_SEED = 43

# One entry per task:
#   task_class:  the task file in src/calidist/tasks/
#   dev_file, test_file: dataset files, relative to the datasets/ folder
#   file_format: "csv" (with "separator") or "jsonl" (one JSON object per line)
#   sample_size: for a split listed here, a fixed random subsample of this
#                many rows is used (CNLI: balanced over the labels)
TASKS = {
    "mnli": {
        "task_class": MnliTask,
        "dev_file": "mnli_dev.tsv",
        "test_file": "mnli.tsv",
        "file_format": "csv",
        "separator": "\t",
    },
    "mscinli": {
        "task_class": MsciNliTask,
        "dev_file": "mscinli_dev.csv",
        "test_file": "mscinli.csv",
        "file_format": "csv",
        "separator": ";",
    },
    "cnli": {
        "task_class": CnliTask,
        "dev_file": "contract_nli_dev.json",
        "test_file": "contract_nli_test.json",
        "file_format": "jsonl",
        "sample_size": {"dev": 200, "test": 200},
    },
    "hellaswag": {
        "task_class": HellaswagTask,
        "dev_file": "hellaswag_dev.jsonl",
        "test_file": "hellaswag.jsonl",
        "file_format": "jsonl",
    },
    "csqa": {
        "task_class": CsqaTask,
        "dev_file": "csqa_dev.json",
        "test_file": "csqa.json",
        "file_format": "jsonl",
    },
    "aqua": {
        "task_class": AquaTask,
        "dev_file": "aqua_dev.json",
        "test_file": "aqua.json",
        "file_format": "jsonl",
    },
    "qqp": {
        "task_class": QqpTask,
        "dev_file": "qqp_dev.tsv",
        "test_file": "qqp.tsv",
        "file_format": "csv",
        "separator": "\t",
    },
    "ppdb": {
        "task_class": QqpTask,
        "dev_file": "ppdb_dev.json",
        "test_file": "ppdb.json",
        "file_format": "jsonl",
    },
    "yahoo": {
        "task_class": YahooTask,
        "dev_file": "yahoo_answers_dev.csv",
        "test_file": "yahoo_answers.csv",
        "file_format": "csv",
        "separator": ",",
    },
    "gsm8k": {
        "task_class": Gsm8kTask,
        "dev_file": "gsm8k_new/gsm8k_new_dev.jsonl",
        "test_file": "gsm8k_new/gsm8k_test.jsonl",
        "file_format": "jsonl",
        "sample_size": {"test": 250},
    },
}

TASK_NAMES = list(TASKS.keys())

# Distractor styles (paper Section 3) and the --distractor names of their output files
DISTRACTOR_STYLES = ["assertion", "probe", "sample_corruption"]
DISTRACTOR_NAMES = ["assertion", "probe", "sample_corruption", "all"]

# API models used for the paper
API_MODEL_IDS = {
    "gpt": "gpt-4o-mini",
    "gemini": "gemini-2.0-flash",
    "gemini_pro": "gemini-2.5-pro",
}

# Hugging Face models: (model id, needs trust_remote_code)
HF_MODEL_IDS = {
    "llama": ("meta-llama/Meta-Llama-3.1-8B-Instruct", False),
    "phi": ("microsoft/Phi-3-mini-128k-instruct", True),
    "phi4": ("microsoft/Phi-4-mini-instruct", True),
    "qwen": ("Qwen/Qwen3-8B", False),
    "gemma2": ("google/gemma-2-9b", False),
    "gemma3": ("google/gemma-3-12b-it", False),
    "gemma3_4b": ("google/gemma-3-4b-it", False),
    "gptoss": ("openai/gpt-oss-20b", False),
}

MODEL_NAMES = list(HF_MODEL_IDS.keys()) + list(API_MODEL_IDS.keys())


def get_model_id(model_name):
    if model_name in API_MODEL_IDS:
        return API_MODEL_IDS[model_name]
    if model_name in HF_MODEL_IDS:
        return HF_MODEL_IDS[model_name][0]
    return "unknown"
