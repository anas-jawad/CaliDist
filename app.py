import argparse
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
import warnings
import pandas as pd
import torch  # type: ignore
from transformers import AutoModelForCausalLM, AutoTokenizer
from openai import OpenAI
from google import genai
import vertexai
from dotenv import load_dotenv

from calidist.llm_backends import GeminiBackend, HuggingFaceBackend, OpenAIBackend
from calidist.processor import Processor
from calidist.tasks.mnli import MnliTask

# Import custom processors
from mscinli import MSciNLI
from cnli import Cnli
from yahoo import Yahoo
from hellaswag import Hellaswag
from csqa import Csqa
from aqua import Aqua
from qqp import Qqp
from gsm8k import Gsm8k

# Load local environment variables securely from a .env file
load_dotenv()
warnings.filterwarnings('ignore')

# ==========================================
# TASK REGISTRY CONFIGURATION
# ==========================================
TASK_REGISTRY = {
    'mscinli':   {'class': MSciNLI,    'fmt': 'csv',   'sep': ';',  'ext': 'csv',   'subdir': ''},
    'mnli':      {'class': MnliTask,     'fmt': 'csv',   'sep': '\t', 'ext': 'tsv',   'subdir': ''},
    'cnli':      {'class': Cnli,       'fmt': 'json',  'lines': True, 'ext': 'json', 'subdir': ''},
    'hellaswag': {'class': Hellaswag,  'fmt': 'json',  'lines': True, 'ext': 'jsonl', 'subdir': ''},
    'csqa':      {'class': Csqa,       'fmt': 'json',  'lines': True, 'ext': 'json', 'subdir': ''},
    'aqua':      {'class': Aqua,       'fmt': 'json',  'lines': True, 'ext': 'json', 'subdir': ''},
    'qqp':       {'class': Qqp,        'fmt': 'csv',   'sep': '\t', 'ext': 'tsv',   'subdir': ''},
    'ppdb':      {'class': Qqp,        'fmt': 'json',  'lines': True, 'ext': 'json', 'subdir': ''},
    'yahoo':     {'class': Yahoo,      'fmt': 'csv',   'sep': ',',  'ext': 'csv',   'subdir': ''},
    'gsm8k':     {'class': Gsm8k,      'fmt': 'json',  'lines': True, 'ext': 'jsonl', 'subdir': 'gsm8k_new'},
    'gsm_p2':    {'class': Gsm8k,      'fmt': 'json',  'lines': True, 'ext': 'jsonl', 'subdir': 'gsm_p2_new'}
}

# Model names used by the API backends (they are also written in the task files)
API_MODEL_IDS = {
    'gpt': "gpt-4o-mini",
    'gemini': "gemini-2.0-flash",
    'gemini_pro': "gemini-2.5-pro",
}

# Hugging Face models: (model id, needs trust_remote_code)
HF_MODEL_IDS = {
    'llama': ("meta-llama/Meta-Llama-3.1-8B-Instruct", False),
    'phi': ("microsoft/Phi-3-mini-128k-instruct", True),
    'phi4': ("microsoft/Phi-4-mini-instruct", True),
    'qwen': ("Qwen/Qwen3-8B", False),
    'gemma2': ("google/gemma-2-9b", False),
    'gemma3': ("google/gemma-3-12b-it", False),
    'gemma3_4b': ("google/gemma-3-4b-it", False),
    'gptoss': ("openai/gpt-oss-20b", False),
}

# Packages whose versions are written to run_info.json
RECORDED_PACKAGES = ["torch", "transformers", "openai", "google-genai", "numpy", "pandas"]


def get_distractor_name(args):
    """Name of the distractor setting, used in the output file name."""
    if args.all_distractor_status:
        return "all"
    names = []
    if args.assertion_status:
        names.append("assertion")
    if args.probe_status:
        names.append("probe")
    if args.sample_corruption_status:
        names.append("sample_corruption")
    if len(names) == 3:
        return "all"
    if len(names) == 0:
        return "none"
    return "_".join(names)


def get_git_commit(repo_dir):
    """The current git commit of the code, or 'unknown' outside a git checkout."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def get_package_versions():
    versions = {}
    for package in RECORDED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def get_model_id(model_name):
    if model_name in API_MODEL_IDS:
        return API_MODEL_IDS[model_name]
    if model_name in HF_MODEL_IDS:
        return HF_MODEL_IDS[model_name][0]
    return "unknown"


def write_run_info(path, args, num_samples, repo_dir):
    """Save what is needed to tell how an output file was made."""
    run_info = {
        "task": args.task,
        "model_name": args.model_name,
        "model_id": get_model_id(args.model_name),
        "split": "dev" if args.dev else "test",
        "distractor": get_distractor_name(args),
        "distractor_count": args.distractor_count,
        "selfcon_baselines": args.selfcon_baselines,
        "input_path": args.input_path,
        "num_samples_in_input": num_samples,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(repo_dir),
        "python_version": platform.python_version(),
        "package_versions": get_package_versions(),
        "command": " ".join(sys.argv),
    }
    with open(path, "w") as run_info_file:
        json.dump(run_info, run_info_file, indent=2)


# Tasks already moved to the shared processor (src/calidist/processor.py).
# The others still use their own file in the repository root.
SHARED_PROCESSOR_TASKS = ['mnli']


def make_backend(model_name, model, tokenizer, task):
    """Wrap the loaded model in the backend that knows how to ask it."""
    if model_name in HF_MODEL_IDS:
        return HuggingFaceBackend(model, tokenizer, task.option_letters, task.match_both_cases)
    if model_name == 'gpt':
        return OpenAIBackend(model, API_MODEL_IDS['gpt'], task.option_letters)
    if model_name in ['gemini', 'gemini_pro']:
        return GeminiBackend(model, API_MODEL_IDS[model_name], task.option_letters)
    raise ValueError(f"Unknown model name: {model_name}")


def get_distractor_styles(args):
    if args.all_distractor_status:
        return ['assertion', 'probe', 'sample_corruption']
    styles = []
    if args.assertion_status:
        styles.append('assertion')
    if args.probe_status:
        styles.append('probe')
    if args.sample_corruption_status:
        styles.append('sample_corruption')
    return styles


def load_data(task, path, cfg):
    """Dynamically parses files depending on extension format configs."""
    if cfg['fmt'] == 'json':
        return pd.read_json(path, lines=cfg.get('lines', False))
    return pd.read_csv(path, sep=cfg.get('sep', ','), index_col=None)

def main():
    parser = argparse.ArgumentParser(description="Get arguments for NLI calibration task.")
    parser.add_argument("--task", type=str, required=True, choices=list(TASK_REGISTRY.keys()), help="Specify the task to run.")
    parser.add_argument("--model_name", type=str, required=True, help="Specify the model execution target.")
    parser.add_argument("--dev", action='store_true', default=False)
    parser.add_argument('--probe', action='store_true', dest='probe_status', default=False)
    parser.add_argument("--assertion", action="store_true", dest="assertion_status")
    parser.add_argument("--sample_corruption", action="store_true", dest="sample_corruption_status", default=False)
    parser.add_argument("--all_distractor", action="store_true", dest="all_distractor_status", default=False)
    parser.add_argument("-dc", "--distractor_count", type=int, default=2)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("-o", "--output_path", type=str)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--selfcon_baselines", action="store_true")
    parser.add_argument("-i", "--input_path", type=str)
    args = parser.parse_args()
    
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    # SECURE KEY DELEGATION
    hf_token = os.getenv("HUGGINGFACE_TOKEN")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    gcp_project = os.getenv("GCP_PROJECT")
    gcp_location = os.getenv("GCP_LOCATION", "us-central1")

    model, tokenizer = None, None
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # ==========================================
    # MODEL INITIALIZATION FACTORY
    # ==========================================
    if args.model_name in HF_MODEL_IDS:
        model_id, trust_remote_code = HF_MODEL_IDS[args.model_name]
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        if args.model_name == 'llama':
            tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(model_id, device_map='auto', torch_dtype=torch.float16, token=hf_token)
        else:
            kwargs = {"device_map": "auto", "torch_dtype": "auto"}
            if "gemma" in args.model_name:
                kwargs["token"] = hf_token
            if trust_remote_code:
                kwargs["trust_remote_code"] = True
            if args.model_name == 'gptoss':
                kwargs["use_kernels"] = True
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    elif args.model_name == 'gpt':
        model = OpenAI(api_key=openai_api_key)
        tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct")
    elif args.model_name == 'gemini':
        model = genai.Client(api_key=gemini_api_key)
        tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct")
    elif args.model_name == 'gemini_pro':
        vertexai.init(project=gcp_project, location=gcp_location)
        model = genai.Client(vertexai=True, project=gcp_project)
        tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct")
    else:
        raise ValueError(f"Unknown model name: {args.model_name}")

    # ==========================================
    # DYNAMIC PATH RESOLUTION
    # ==========================================
    cfg = TASK_REGISTRY[args.task]

    # Outputs go to outputs/<task>/<model>/ unless -o is given
    if not args.output_path:
        args.output_path = os.path.join(script_dir, 'outputs', args.task, args.model_name)
    os.makedirs(args.output_path, exist_ok=True)

    if not args.input_path:
        filename = f"{cfg['subdir']}_dev.{cfg['ext']}" if args.task in ['gsm8k', 'gsm_p2'] else f"{args.task}_dev.{cfg['ext']}"
        if args.task == 'cnli': filename = 'contract_nli_dev.json'
        if args.task == 'yahoo': filename = 'yahoo_answers_dev.csv'
        
        dev_path = os.path.join(script_dir, 'datasets', cfg['subdir'], filename) if args.dev else ""
        
        test_filename = f"{args.task}.{cfg['ext']}"
        if args.task == 'cnli': test_filename = 'contract_nli_test.json'
        if args.task == 'yahoo': test_filename = 'yahoo_answers.csv'
        if args.task in ['gsm8k', 'gsm_p2']: test_filename = f"{args.task}_test.jsonl"
        
        args.input_path = dev_path if args.dev else os.path.join(script_dir, 'datasets', cfg['subdir'], test_filename)

    # Load and Sample Data Safely
    df_data = load_data(args.task, args.input_path, cfg)
    
    if args.task == 'cnli':
        df_data = df_data.groupby('label', group_keys=False).apply(
            lambda x: x.sample(min(len(x), 200 // df_data['label'].nunique()), random_state=43)
        ).reset_index(drop=True)
    elif args.task in ['gsm8k', 'gsm_p2'] and not args.dev:
        df_data = df_data.sample(n=min(len(df_data), 250), random_state=43).reset_index(drop=True)

    # ==========================================
    # RUN THE MODEL
    # ==========================================
    verbose = bool(args.verbose)

    split = 'dev' if args.dev else 'test'
    if args.selfcon_baselines:
        file_stem = f"selfcon_baselines_{split}"
    else:
        file_stem = f"{get_distractor_name(args)}_{split}"
    save_path = os.path.join(args.output_path, f"{file_stem}.jsonl")
    run_info_path = os.path.join(args.output_path, f"{file_stem}_run_info.json")

    if args.task in SHARED_PROCESSOR_TASKS:
        logging.basicConfig(
            filename=os.path.join(args.output_path, f"{file_stem}.log"),
            filemode='w',
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
        )
        task = cfg['class']()
        backend = make_backend(args.model_name, model, tokenizer, task)
        processor = Processor(
            task, backend,
            distractor_styles=get_distractor_styles(args),
            distractor_count=args.distractor_count,
            selfcon_baselines=args.selfcon_baselines,
            verbose=verbose,
            logger=logging.getLogger('calidist'),
        )
        df_output = processor.run(df_data)
    else:
        if args.task == 'mscinli' and args.model_name in ['gemini', 'gemini_pro']:
            # The separate Gemini-only MSciNLI processor was removed; Gemini support for
            # MSciNLI returns when MSciNLI moves to the shared processor.
            raise NotImplementedError("MSciNLI with Gemini is not supported yet.")

        task_processor = cfg['class'](
            dev=args.dev, output_path=args.output_path, task=args.task, model_name=args.model_name,
            model=model, tokenizer=tokenizer, selfcon_baselines=args.selfcon_baselines,
            assertion_status=args.assertion_status, probe_status=args.probe_status,
            sample_corruption_status=args.sample_corruption_status,
            all_distractor_status=args.all_distractor_status,
            distractor_count=args.distractor_count, verbose=verbose,
        )
        task_processor.get_all_responses(df_data)
        df_output = task_processor.get_outputs()

    # Save the raw outputs; scripts/evaluate.py computes the calibration from them
    df_output.to_json(save_path, orient='records', lines=True)
    write_run_info(run_info_path, args, len(df_data), script_dir)
    print(f"\n*** Outputs saved as {save_path} ***\n")

if __name__ == "__main__":
    main()