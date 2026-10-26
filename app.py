import argparse
import os
import warnings
import pandas as pd
import torch  # type: ignore
from transformers import AutoModelForCausalLM, AutoTokenizer
from openai import OpenAI
from google import genai
import vertexai
from dotenv import load_dotenv

# Import custom processors
from mscinli import MSciNLI
from mscinli_gemini import MSciNLI_Gemini
from mnli import Mnli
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
    'mnli':      {'class': Mnli,       'fmt': 'csv',   'sep': '\t', 'ext': 'tsv',   'subdir': ''},
    'cnli':      {'class': Cnli,       'fmt': 'json',  'lines': True, 'ext': 'json', 'subdir': ''},
    'hellaswag': {'class': Hellaswag,  'fmt': 'json',  'lines': True, 'ext': 'jsonl', 'subdir': ''},
    'csqa':      {'class': Csqa,       'fmt': 'json',  'lines': True, 'ext': 'json', 'subdir': ''},
    'aqua':      {'class': Aqua,       'fmt': 'json',  'lines': True, 'ext': 'json', 'subdir': ''},
    'qqp':       {'class': Qqp,        'fmt': 'csv',   'sep': '\t', 'ext': 'tsv',   'subdir': ''},
    'ppdb':      {'class': Qqp,        'fmt': 'json',  'lines': True, 'ext': 'json', 'subdir': ''},
    'yahoo':     {'class': Yahoo,      'fmt': 'csv',   'sep': ',',  'ext': 'csv',   'subdir': '', 'out_suffix': '_answers'},
    'gsm8k':     {'class': Gsm8k,      'fmt': 'json',  'lines': True, 'ext': 'jsonl', 'subdir': 'gsm8k_new'},
    'gsm_p2':    {'class': Gsm8k,      'fmt': 'json',  'lines': True, 'ext': 'jsonl', 'subdir': 'gsm_p2_new'}
}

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
    parser.add_argument("--selfcon", action="store_true", dest="selfcon_status", default=False)
    parser.add_argument("--synonym_lexical", action="store_true", dest="synonym_lexical_status", default=False)
    parser.add_argument("--all_distractor", action="store_true", dest="all_distractor_status", default=False)
    parser.add_argument("-dc", "--distractor_count", type=int, default=2)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("-o", "--output_path", type=str)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--selfcon_baselines", action="store_true")
    parser.add_argument("--temp_scale", action="store_true")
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
    if args.model_name == 'llama':
        model_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id, device_map='auto', torch_dtype=torch.float16, token=hf_token)
    elif args.model_name in ['phi', 'phi4', 'qwen', 'gemma2', 'gemma3', 'gemma3_4b', 'gptoss']:
        lookup = {
            'phi': ("microsoft/Phi-3-mini-128k-instruct", True),
            'phi4': ("microsoft/Phi-4-mini-instruct", True),
            'qwen': ("Qwen/Qwen3-8B", False),
            'gemma2': ("google/gemma-2-9b", False),
            'gemma3': ("google/gemma-3-12b-it", False),
            'gemma3_4b': ("google/gemma-3-4b-it", False),
            'gptoss': ("openai/gpt-oss-20b", False)
        }
        mid, trust = lookup[args.model_name]
        tokenizer = AutoTokenizer.from_pretrained(mid, token=hf_token)
        kwargs = {"device_map": "auto", "torch_dtype": "auto", "token": hf_token} if "gemma" in args.model_name else {"device_map": "auto", "torch_dtype": "auto"}
        if trust: kwargs["trust_remote_code"] = True
        if args.model_name == 'gptoss': kwargs["use_kernels"] = True
        model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)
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

    # ==========================================
    # DYNAMIC PATH RESOLUTION
    # ==========================================
    cfg = TASK_REGISTRY[args.task]
    out_suffix = cfg.get('out_suffix', '')
    task_dir_name = f"{args.task}{out_suffix}"

    if not args.output_path:
        sub_folder = 'baselines' if args.selfcon_baselines else ''
        args.output_path = os.path.join(script_dir, 'results', task_dir_name, args.model_name, sub_folder)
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
    
    if args.task == 'mscinli':
        df_data = df_data.head(10)
    elif args.task == 'cnli':
        df_data = df_data.groupby('label', group_keys=False).apply(
            lambda x: x.sample(min(len(x), 200 // df_data['label'].nunique()), random_state=43)
        ).reset_index(drop=True)
    elif args.task in ['gsm8k', 'gsm_p2'] and not args.dev:
        df_data = df_data.sample(n=min(len(df_data), 250), random_state=43).reset_index(drop=True)

    # ==========================================
    # ENGINE RUNNER EXECUTION
    # ==========================================
    verbose = bool(args.verbose)
    
    # Instantiate processors dynamically using keyword arguments mapping
    common_args = {
        'dev': args.dev, 'output_path': args.output_path, 'task': args.task, 'model_name': args.model_name,
        'selfcon_baselines': args.selfcon_baselines, 'assertion_status': args.assertion_status,
        'probe_status': args.probe_status, 'sample_corruption_status': args.sample_corruption_status,
        'all_distractor_status': args.all_distractor_status, 'distractor_count': args.distractor_count, 'verbose': verbose
    }

    if args.task == 'mscinli' and args.model_name in ['gemini', 'gemini_pro']:
        task_processor = MSciNLI_Gemini(**common_args)
    else:
        # Inject standard model/tokenizer architectures and specific task toggles dynamically
        extended_args = {**common_args, 'model': model, 'tokenizer': tokenizer}
        if args.task not in ['qqp', 'ppdb']: 
            extended_args['temp_scale'] = args.temp_scale
        if args.task in ['mnli', 'cnli', 'hellaswag', 'csqa', 'gsm8k', 'gsm_p2']:
            extended_args['selfcon_status'] = args.selfcon_status
            extended_args['synonym_lexical_status'] = args.synonym_lexical_status
            
        task_processor = cfg['class'](**extended_args)

    task_processor.get_all_responses(df_data)

    # Handle Outputs cleanly
    df_output = task_processor.df_selfcon_baselines if args.selfcon_baselines else task_processor.df_new
    suffix = 'self_consistency.json' if args.selfcon_baselines else f"{task_processor.misdirection_types}_{'dev' if args.dev else 'test'}.json"
    save_path = os.path.join(args.output_path, f"output_{args.model_name}_{args.task}_{suffix}")
    
    df_output.to_json(save_path, orient='records', lines=True)
    print(f"\n*** Progress saved as {save_path} ***\n")

if __name__ == "__main__":
    main()