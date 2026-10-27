"""
Run one model on one task and save its raw outputs.

For every sample the model answers the original question and then the same
question under each distractor. The replies are saved to
outputs/<task>/<model>/<distractor>_<split>.jsonl; scripts/evaluate.py
computes the calibration from them.

Examples:
    python app.py --task mnli --model_name llama --dev --assertion
    python app.py --task mnli --model_name llama --assertion
    python app.py --task csqa --model_name gpt --all_distractor
    python app.py --task csqa --model_name gpt --selfcon_baselines
"""
import argparse
import logging
import os
import sys
import warnings

from dotenv import load_dotenv

# The calidist package lives in src/; add it to the import path so app.py runs
# from a plain clone, without `pip install -e .`
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from calidist.config import API_MODEL_IDS, DISTRACTOR_STYLES, HF_MODEL_IDS, MODEL_NAMES, TASK_NAMES, TASKS  # noqa: E402
from calidist.data import get_split_path, load_split  # noqa: E402
from calidist.llm_backends import GeminiBackend, HuggingFaceBackend, OpenAIBackend  # noqa: E402
from calidist.processor import Processor  # noqa: E402
from calidist.run_info import write_run_info  # noqa: E402

# Read API keys and tokens from a .env file (see .env.example)
load_dotenv()
warnings.filterwarnings('ignore')


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run a model on a task and save its raw outputs.")
    parser.add_argument("--task", type=str, required=True, choices=TASK_NAMES, help="Task to run.")
    parser.add_argument("--model_name", type=str, required=True, choices=MODEL_NAMES, help="Model to run.")
    parser.add_argument("--dev", action='store_true', default=False, help="Use the dev split (default: test).")
    parser.add_argument("--assertion", action="store_true", dest="assertion_status")
    parser.add_argument('--probe', action='store_true', dest='probe_status', default=False)
    parser.add_argument("--sample_corruption", action="store_true", dest="sample_corruption_status", default=False)
    parser.add_argument("--all_distractor", action="store_true", dest="all_distractor_status", default=False,
                        help="All three distractor styles.")
    parser.add_argument("-dc", "--distractor_count", type=int, default=2,
                        help="m: how often each other label is used by assertion distractors.")
    parser.add_argument("--selfcon_baselines", action="store_true",
                        help="Sample 15 answers per question for the self-consistency baselines instead.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("-o", "--output_path", type=str, help="Output folder (default: outputs/<task>/<model>/).")
    parser.add_argument("-i", "--input_path", type=str, help="Dataset file to use instead of the task's split.")
    parser.add_argument("--datasets_dir", type=str, default=os.path.join(REPO_ROOT, "datasets"))
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Show every original and distracted answer, also in the log file.")
    return parser.parse_args()


def get_distractor_styles(args):
    if args.all_distractor_status:
        return list(DISTRACTOR_STYLES)
    styles = []
    if args.assertion_status:
        styles.append('assertion')
    if args.probe_status:
        styles.append('probe')
    if args.sample_corruption_status:
        styles.append('sample_corruption')
    return styles


def get_distractor_name(styles):
    """Name of the distractor setting, used in the output file name."""
    if len(styles) == 3:
        return "all"
    if len(styles) == 0:
        return "none"
    return "_".join(styles)


def load_model(model_name):
    """The loaded model (or API client) and, for Hugging Face models, its tokenizer."""
    # Imported here so the API models work without the GPU libraries
    if model_name in HF_MODEL_IDS:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_token = os.getenv("HUGGINGFACE_TOKEN")
        model_id, trust_remote_code = HF_MODEL_IDS[model_name]
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        if model_name == 'llama':
            tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(model_id, device_map='auto', torch_dtype=torch.float16, token=hf_token)
        else:
            kwargs = {"device_map": "auto", "torch_dtype": "auto"}
            if "gemma" in model_name:
                kwargs["token"] = hf_token
            if trust_remote_code:
                kwargs["trust_remote_code"] = True
            if model_name == 'gptoss':
                kwargs["use_kernels"] = True
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        return model, tokenizer

    if model_name == 'gpt':
        from openai import OpenAI
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY")), None

    if model_name == 'gemini':
        from google import genai
        return genai.Client(api_key=os.getenv("GEMINI_API_KEY")), None

    if model_name == 'gemini_pro':
        import vertexai
        from google import genai
        gcp_project = os.getenv("GCP_PROJECT")
        vertexai.init(project=gcp_project, location=os.getenv("GCP_LOCATION", "us-central1"))
        return genai.Client(vertexai=True, project=gcp_project), None

    raise ValueError(f"Unknown model name: {model_name}")


def make_backend(model_name, model, tokenizer, task):
    """Wrap the loaded model in the backend that knows how to ask it."""
    if model_name in HF_MODEL_IDS:
        return HuggingFaceBackend(model, tokenizer, task.option_letters,
                                  task.match_both_cases, task.match_space_prefixed)
    if model_name == 'gpt':
        return OpenAIBackend(model, API_MODEL_IDS['gpt'], task.option_letters, task.openai_settings,
                             task.match_both_cases)
    if model_name in ['gemini', 'gemini_pro']:
        return GeminiBackend(model, API_MODEL_IDS[model_name], task.option_letters, task.gemini_settings,
                             task.match_both_cases)
    raise ValueError(f"Unknown model name: {model_name}")


def main():
    args = parse_arguments()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    split = 'dev' if args.dev else 'test'
    styles = get_distractor_styles(args)
    if not styles and not args.selfcon_baselines:
        raise SystemExit("Choose a distractor (--assertion, --probe, --sample_corruption, --all_distractor) "
                         "or --selfcon_baselines.")

    # Outputs go to outputs/<task>/<model>/ unless -o is given
    if not args.output_path:
        args.output_path = os.path.join(REPO_ROOT, 'outputs', args.task, args.model_name)
    os.makedirs(args.output_path, exist_ok=True)
    if args.selfcon_baselines:
        file_stem = f"selfcon_baselines_{split}"
    else:
        file_stem = f"{get_distractor_name(styles)}_{split}"
    save_path = os.path.join(args.output_path, f"{file_stem}.jsonl")
    run_info_path = os.path.join(args.output_path, f"{file_stem}_run_info.json")

    logging.basicConfig(
        filename=os.path.join(args.output_path, f"{file_stem}.log"),
        filemode='w',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    df_data = load_split(args.datasets_dir, args.task, split, args.input_path)
    input_path = args.input_path
    if input_path is None:
        input_path = get_split_path(args.datasets_dir, args.task, split)

    task = TASKS[args.task]["task_class"]()
    model, tokenizer = load_model(args.model_name)
    backend = make_backend(args.model_name, model, tokenizer, task)
    processor = Processor(
        task, backend,
        distractor_styles=styles,
        distractor_count=args.distractor_count,
        selfcon_baselines=args.selfcon_baselines,
        verbose=bool(args.verbose),
        logger=logging.getLogger('calidist'),
    )
    df_output = processor.run(df_data)

    # Save the raw outputs; scripts/evaluate.py computes the calibration from them
    df_output.to_json(save_path, orient='records', lines=True)
    run_settings = {
        "task": args.task,
        "model_name": args.model_name,
        "split": split,
        "distractor": get_distractor_name(styles),
        "distractor_count": args.distractor_count,
        "selfcon_baselines": args.selfcon_baselines,
        "input_path": os.path.relpath(input_path, REPO_ROOT),
    }
    write_run_info(run_info_path, run_settings, len(df_data), REPO_ROOT)
    print(f"\n*** Outputs saved as {save_path} ***\n")


if __name__ == "__main__":
    main()
