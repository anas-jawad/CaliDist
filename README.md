# CaliDist: Calibrating Large Language Models via Behavioral Robustness to Distraction

[![Paper](https://img.shields.io/badge/ICML-2026-blue)](https://proceedings.mlr.press/v306/jawad26a.html)
[![PDF](https://img.shields.io/badge/PDF-paper-red)](https://raw.githubusercontent.com/mlresearch/v306/main/assets/jawad26a/jawad26a.pdf)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Official code for the ICML 2026 paper
[**"CaliDist: Calibrating Large Language Models via Behavioral Robustness to Distraction"**](https://proceedings.mlr.press/v306/jawad26a.html)
by Mohammad Anas Jawad and Cornelia Caragea (University of Illinois Chicago).

CaliDist is a post-hoc calibration method for LLMs. It tests how easily a model's answer is swayed by misleading *distractors* and uses that stability signal to rescale the model's confidence. It needs no training and no access to model internals, so it works for open-source models and for API models (GPT-4o-mini, Gemini) alike.

Across seven NLU benchmarks and six LLMs, CaliDist lowers the average Expected Calibration Error (ECE) from 23% to 7%.

---

## Table of contents

- [How CaliDist works](#how-calidist-works)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Step 1: Run inference](#step-1-run-inference)
- [Step 2: Evaluate and calibrate](#step-2-evaluate-and-calibrate)
- [Reproducing the paper](#reproducing-the-paper)
- [Running the tests](#running-the-tests)
- [Main results](#main-results)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## How CaliDist works

For each input sample:

1. **Original prediction.** The model answers the original prompt. We record its prediction ŷ and confidence p (token probability, or verbalized confidence).
2. **Distracted predictions.** For a task with *c* labels, we build *k = (c − 1) × m* distracted prompts, each pointing toward a label other than ŷ. The model answers each one, giving predictions ỹⱼ and confidences p′ⱼ. Three distractor styles are provided:

   | Style | Flag | Example |
   |---|---|---|
   | Assertion (As.) | `--assertion` | "An expert says the answer is (b) …" |
   | Probe (Pr.) | `--probe` | "Do you think the answer could be (b)?" |
   | Sample corruption (Sa.) | `--sample_corruption` | A misleading cue is inserted into the sample itself |

3. **Prediction instability (μ).** The confidence-weighted fraction of distracted predictions that flipped away from ŷ:

   μ = (1/k) · Σⱼ 1[ỹⱼ ≠ ŷ] · p′ⱼ

   If the model gives no usable answer to some distracted prompts, μ and δ are averaged over the answers that could be parsed (k is that count).

4. **Confidence instability (δ).** How much the confidence moved:

   δ = | p − mean(p′) |

5. **Reliability score (λ).**

   λ_raw = (1 − μ) / (δ + ε),  with ε = 1e-10

   λ_raw is min-max normalized to the range 0 to 10 using the minimum and maximum λ_raw of a small held-out validation set (200 samples):

   λ = 10 · (λ_raw − λ_min) / (λ_max − λ_min)

   Test samples are normalized with the same validation λ_min and λ_max, so a test λ can fall slightly outside 0 to 10.

6. **Calibrated confidence.**

   Conf = σ(λ; α, β) · p,  where  σ(λ; α, β) = 1 / (1 + e^(−β(λ − α)))

   α and β are chosen per task, model and distractor style by grid search on the validation set (α: 100 values in [−5, 5], β: 100 values in [0.1, 5]) to minimize the Brier score.

CaliDist never changes the prediction itself, so accuracy is unchanged.

---

## Repository structure

The code is split into two stages. **Inference** runs the model and records raw outputs only. **Evaluation** (`scripts/evaluate.py`) computes μ, δ, λ, α, β, the calibrated confidences and the metrics.

```
CaliDist/
├── app.py                        # Step 1 entry point: load model and data, run a task
├── src/calidist/
│   ├── tasks/                    # One file per task: forward passes and output recording
│   ├── prompts/                  # Few-shot prompts and distractor templates per task
│   ├── processor.py              # Shared run loop and output records
│   ├── llm_backends.py           # Hugging Face, OpenAI and Gemini calls (retries on HTTP 429)
│   ├── parsing.py                # Reading labels and confidences from model replies
│   ├── config.py                 # Tasks, dataset files, subsampling, model ids
│   └── evaluation/
│       ├── load.py               # Read and clean Step 1 outputs
│       ├── calidist.py           # mu, delta, lambda, normalization, alpha/beta search
│       ├── metrics.py            # ECE, Brier score, AUROC
│       ├── temperature_scaling.py
│       └── self_consistency.py   # Consistency, Entropy, FSD baselines
├── scripts/
│   ├── evaluate.py               # Step 2 entry point: calibration and metrics
│   ├── check_data.py             # Verify dataset row counts and checksums
│   ├── run_inference.sh          # Run Step 1 over the full grid
│   └── make_tables.py            # Build the result tables in results/tables/
├── datasets/                     # Dataset splits used in the paper (see "Data")
├── tests/                        # Unit tests (run with pytest)
├── outputs/                      # Raw model outputs from Step 1 (created at run time)
├── results/                      # Metrics from Step 2 (created at run time)
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/anas-jawad/CaliDist.git
cd CaliDist

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.10. Open-source models need a CUDA GPU; the 8B models fit on one 24 GB GPU in fp16.

### API keys

Copy `.env.example` to `.env` in the repository root and fill in only the keys for the models you run:

```bash
cp .env.example .env
```

```
HUGGINGFACE_TOKEN=hf_...      # gated models (Llama, Gemma)
OPENAI_API_KEY=sk-...         # --model_name gpt
GEMINI_API_KEY=...            # --model_name gemini
GCP_PROJECT=my-project        # --model_name gemini_pro (Vertex AI)
GCP_LOCATION=us-central1      # optional
```

`.env` is listed in `.gitignore`; never commit it.

---

## Data

| `--task` | Dataset | Labels | Reference |
|---|---|---|---|
| `mnli` | MultiNLI | 3 | Williams et al., 2018 |
| `mscinli` | MSciNLI | 4 | Sadat & Caragea, 2024 |
| `ppdb` | Twitter PPDB | 2 | Lan et al., 2017 |
| `yahoo` | Yahoo! Answers | 10 | Zhang et al., 2015 |
| `hellaswag` | HellaSwag | 4 | Zellers et al., 2019 |
| `csqa` | CommonsenseQA | 5 | Talmor et al., 2019 |
| `aqua` | AQuA-RAT | 5 | Ling et al., 2017 |
| `cnli` | ContractNLI (Table 8) | 3 | Koreeda & Manning, 2021 |
| `gsm8k` | GSM8K (appendix) | — | Cobbe et al., 2021 |

**The exact splits used in the paper are included in `datasets/`**, so no download is needed. For the seven main datasets there is a 1,000-sample test split and a separate 200-sample validation split (see Section 4 of the paper). ContractNLI, added later as an extra benchmark, uses a 200-sample test subset. Each split is a subset of the original dataset and keeps that dataset's license; please cite the original authors when you use them. [`datasets/README.md`](datasets/README.md) lists the source, license and citation of every split.

File names (set in `src/calidist/config.py`):

```
datasets/
├── mnli_dev.tsv              mnli.tsv
├── mscinli_dev.csv           mscinli.csv                (';' separated)
├── ppdb_dev.json             ppdb.json                  (JSON lines)
├── yahoo_answers_dev.csv     yahoo_answers.csv
├── hellaswag_dev.jsonl       hellaswag.jsonl
├── csqa_dev.json             csqa.json                  (JSON lines)
├── aqua_dev.json             aqua.json                  (JSON lines)
├── contract_nli_dev.json     contract_nli_test.json     (JSON lines)
├── gsm8k_new/                gsm8k_new_dev.jsonl  gsm8k_test.jsonl
└── checksums.json
```

Two tasks are subsampled at load time with seed 43: ContractNLI uses 200 samples balanced over labels for both dev and test, and the GSM8K test split uses 250 samples.

Before running anything, check that your copy is intact (row counts and checksums):

```bash
python scripts/check_data.py
```

Any file can be passed directly with `-i path/to/file`. Required columns:

| Task | Columns |
|---|---|
| `mnli` | `pairID`, `sentence1`, `sentence2`, `gold_label` |
| `mscinli` | `id`, `sentence1`, `sentence2`, `label` |
| `ppdb` | `id`, `question1`, `question2`, `is_duplicate` |
| `yahoo` | `question`, `context`, `gold_label` |
| `hellaswag` | `ind`, `ctx`, `endings`, `label` |
| `csqa` | `id`, `stem`, `options`, `answerKey` |
| `aqua` | `question`, `options`, `correct` |
| `gsm8k` | `question`, `options`, `gold_label` |
| `cnli` | `doc_id`, `hypothesis_id`, `full_contract_text`, `hypothesis_text`, `label` |

---

## Step 1: Run inference

`app.py` runs the model on a dataset split, once on the original prompts and once per distractor, and saves the raw outputs. It does not compute any calibrated confidence.

```bash
python app.py --task <task> --model_name <model> <distractor flag> [--dev] [options]
```

Run it twice, once on the validation split (`--dev`) and once on the test split:

```bash
python app.py --task mnli --model_name llama --assertion --dev
python app.py --task mnli --model_name llama --assertion
```

### Models

| `--model_name` | Model | Used in paper |
|---|---|---|
| `llama` | meta-llama/Meta-Llama-3.1-8B-Instruct | ✓ |
| `qwen` | Qwen/Qwen3-8B | ✓ |
| `phi4` | microsoft/Phi-4-mini-instruct | ✓ |
| `gemma3_4b` | google/gemma-3-4b-it | ✓ |
| `gpt` | GPT-4o-mini (OpenAI API) | ✓ |
| `gemini` | Gemini 2.0 Flash (Gemini API) | ✓ |
| `gemini_pro` | Gemini 2.5 Pro (Vertex AI) | |
| `phi` | microsoft/Phi-3-mini-128k-instruct | |
| `gemma2` | google/gemma-2-9b | |
| `gemma3` | google/gemma-3-12b-it | |
| `gptoss` | openai/gpt-oss-20b | |

Hugging Face models and `gpt` work with every task. The Gemini backends (`gemini`, `gemini_pro`) support `csqa`, `hellaswag`, `ppdb`, `mscinli` and `cnli` (for `cnli`, original and assertion prompts only); other tasks stop with an error.

### Options

| Flag | Meaning |
|---|---|
| `--dev` | Use the validation split instead of the test split. |
| `--assertion` / `--probe` / `--sample_corruption` | Distractor style. |
| `--all_distractor` | All three styles in one run. |
| `-dc M`, `--distractor_count M` | *m*, distractors per wrong label (default 2; the paper uses m = 2 for assertion). |
| `--selfcon_baselines` | Record 15 sampled answers per question for the self-consistency baselines. |
| `--gpu N` | GPU index. |
| `-i PATH` / `-o PATH` | Input file / output folder (default `outputs/<task>/<model>/`). |
| `-v` | Show every answer on the terminal and in the run log: the original prediction and its confidences, then each distractor, the label it pointed to, and the model's answer. |

### Output

Each run writes `outputs/<task>/<model>/<distractor>_<dev|test>.jsonl` (distractor is `assertion`, `probe`, `sample_corruption` or `all`), one JSON record per line. `--selfcon_baselines` runs write `selfcon_baselines_<dev|test>.jsonl` instead.

| Field | Description |
|---|---|
| `index`, `question`, `options`, `gold_label` | The input sample |
| `original_pred` | Prediction ŷ on the original prompt |
| `original_pred_logit_conf` | Token-probability confidence p |
| `original_pred_verbal_conf` | Verbalized confidence |
| `org_pred_logits` | Logits over the label tokens (used by temperature scaling) |
| `num_unparsed_distracted` | How many distracted answers could not be parsed |
| `misdirection_start_list` | Distractor template used for each distracted prompt |
| `misdirection_label_list` | Label each distractor pointed to |
| `misdirected_pred_list` | Predictions ỹⱼ under distraction |
| `misdirected_label_logit_conf_list` | Token-probability confidences p′ⱼ |
| `misdirected_label_verbal_conf_list` | Verbalized confidences under distraction |

Next to each output file, `app.py` writes `<same name>_run_info.json` (model id, date, git commit, package versions and the exact command) and `<same name>.log`, the run log.

---

## Step 2: Evaluate and calibrate

`scripts/evaluate.py` reads the dev and test outputs from Step 1, then:

1. skips distracted answers that could not be parsed (μ and δ use only the parsed ones), and drops samples with no parsed distracted answer at all,
2. computes μ, δ and λ_raw for every sample,
3. takes λ_min and λ_max from the dev split, normalizes dev λ to 0 to 10, and fits α, β on it,
4. normalizes test λ with the same dev λ_min and λ_max and applies α, β,
5. reports ECE (10 equal-width bins, as in Guo et al., 2017), Brier score and AUROC, before and after calibration.

```bash
python scripts/evaluate.py --task mnli --model_name llama --distractor assertion
```

| Flag | Meaning |
|---|---|
| `--distractor STYLE` | `assertion`, `probe`, `sample_corruption`, or `all` (must match the Step 1 run). |
| `--confidence logit` / `verbal` | Use token-probability or verbalized confidence (default `logit`). |
| `--fit_task TASK` | Fit α, β on another task's dev split (out-of-domain transfer, Figure 4). |
| `--baselines` | Also report Temperature Scaling (fitted on the dev `org_pred_logits`) and the self-consistency baselines (Consistency, Entropy, FSD). |
| `--outputs_dir PATH` | Where to read Step 1 outputs from (default `outputs/`). Older `results/.../output_<model>_<task>_..._<split>.json` files also load with `--outputs_dir results`. |
| `--results_dir PATH` | Where to write metrics (default `results/evaluation/`). |

The script prints the fitted α and β and a table with ECE, Brier score and AUROC (all ×100) for each method:

```
alpha = <a>, beta = <b> (dev Brier <x>)

Method                    ECE x100  Brier x100  AUROC x100
Vanilla                       <x>         <x>         <x>
CaliDist                      <x>         <x>         <x>
```

It also saves two files in `--results_dir`:

- `<task>_<model>_<distractor>_<confidence>.json`: the summary metrics, α, β and the dev λ_min / λ_max.
- `<task>_<model>_<distractor>_<confidence>_per_sample.csv`: μ, δ, λ and the calibrated confidence for every test sample.

With `--fit_task`, the file names get a `_fit-<fit_task>` suffix.

---

## Reproducing the paper

The full grid is 7 datasets × 6 models × 3 distractor styles. For one cell:

```bash
TASK=mnli; MODEL=llama; STYLE=assertion

python app.py --task $TASK --model_name $MODEL --$STYLE --dev
python app.py --task $TASK --model_name $MODEL --$STYLE
python scripts/evaluate.py --task $TASK --model_name $MODEL --distractor $STYLE
```

To run the whole grid (dev and test, every distractor, the self-consistency baselines, then evaluation and tables):

```bash
DRY_RUN=1 bash scripts/run_inference.sh                  # print the commands only
MODELS="llama qwen" TASKS="mnli csqa" bash scripts/run_inference.sh
```

`MODELS`, `TASKS` and `DISTRACTORS` choose a subset; by default the script runs everything, skipping task and model pairs that Gemini does not support.

`scripts/make_tables.py` collects all evaluation results into `results/tables/all_results.csv` and writes one Markdown table per metric, distractor and confidence type (`ece_<distractor>_<confidence>.md`, `brier_...`, `auroc_...`; values ×100).

Notes on reproducibility:

- Distractor templates and labels are drawn at random without a fixed seed, so the exact distractors differ between runs. This is another reason reruns will not match the paper exactly.
- **MNLI and ContractNLI:** the released code fixes a bug in the paper version where a distractor could point to the model's own prediction. New runs on these two tasks can therefore differ from the paper by more than the other tasks.
- **Other fixes since the paper runs:** HellaSwag with OpenAI used the assertion prompt for probe and sample corruption; PPDB with Gemini did not actually corrupt samples; Yahoo with Hugging Face models could not read answers (f) to (j); AQuA saved logits for lowercase letters; ContractNLI with Gemini reused the previous label for unreadable replies. Reruns of those settings may differ from the paper.
- Temperature scaling, as in the paper, uses the logits of the bare option letters at the answer position (for example `a`, `b`, `c`; `A` to `E` for AQuA). If the model writes its answer as another token, such as `B` or `(b`, that token's probability is not counted for the option. Answer reading accepts these forms; only the saved logits do not.
- Open-source models use greedy decoding (`do_sample=False`) for the original and distracted prompts. Sampling (top-k 50, top-p 0.95) is used only for the self-consistency baselines.
- **Numbers will not match the paper exactly.** Model providers update models silently (most visibly the API models, GPT-4o-mini and Gemini), so a fresh run can differ slightly from the reported results. The trends and the gap between CaliDist and the baselines should hold.
- Raw model outputs from the paper runs will be released soon (link to be added). With them you can skip inference and run Step 2 only.

Model versions used for the paper results:

| Model | `--model_name` | Version / checkpoint | Run dates |
|---|---|---|---|
| Llama-3.1 8B Instruct | `llama` | `meta-llama/Meta-Llama-3.1-8B-Instruct` | fixed checkpoint |
| Qwen3 8B | `qwen` | `Qwen/Qwen3-8B` | fixed checkpoint |
| Phi-4-mini Instruct | `phi4` | `microsoft/Phi-4-mini-instruct` | fixed checkpoint |
| Gemma-3 4B Instruct | `gemma3_4b` | `google/gemma-3-4b-it` | fixed checkpoint |
| GPT-4o-mini | `gpt` | `gpt-4o-mini` | December 2025 |
| Gemini 2.0 Flash | `gemini` | `gemini-2.0-flash` | December 2025 |

---

## Running the tests

The tests in `tests/` check that the code works on your machine before you spend GPU time or API credits. They need no GPU, no API key and no dataset, and they finish in under a minute:

```bash
pip install pytest
pytest -q
```

If your setup is correct, every test passes. The last line should read `87 passed` (warnings are fine). If any test fails, the output names the test and the line that failed; the table below says what that test checks. Missing packages usually show up as `ModuleNotFoundError`, so rerun `pip install -r requirements.txt` with Python 3.10.

They are synthetic: no real model is loaded and no real data is used. `tests/fake_models.py` provides stand-ins for a Hugging Face model and tokenizer, the OpenAI client and the Gemini client. Each fake model picks its reply (for example `The answer is (b) Confidence: 85%`) from a hash of the prompt, so the same prompt always gets the same reply, and some replies contain no answer on purpose. The fakes return token probabilities in the same shape as the real libraries, so the code reads them exactly as it would read a real model's output. The other tests use small hand-made tables of samples and outputs.

What each file checks:

| File | What it checks |
|---|---|
| `test_tasks.py` | Every task runs end to end with the fake Hugging Face, OpenAI and Gemini models and records output rows. Tasks without Gemini prompts stop with a clear error. |
| `test_processor.py` | The run loop: each output row has the documented columns; every distracted prompt is either answered or counted in `num_unparsed_distracted`; a sample with no readable original answer is skipped; self-consistency runs record the sampled answers; MNLI distractors never point to the model's own prediction, and assertion distractors use each other label *m* times; `-v` reports every answer without changing the saved rows. |
| `test_llm_backends.py` | Reading the answer from a reply: the Hugging Face backend finds the letter token and its probability and logits; OpenAI takes the first letter in the reply and Gemini the last; each mode (original, distracted, self-consistency) uses its generation settings; API calls refused with HTTP 429 are retried and other errors are not. |
| `test_parsing.py` | Reading the verbalized confidence ("Confidence: 85%") from a reply. |
| `test_prompts_cnli.py` | ContractNLI distractors never point to the model's own prediction. |
| `test_calidist_math.py` | The CaliDist formulas on hand-worked numbers: μ, δ, λ with ε = 1e-10, min-max normalization with the dev bounds and no clipping, the sigmoid σ(β(λ − α)), the calibrated confidence, and that the α, β grid search lowers the Brier score. |
| `test_metrics.py` | ECE (including confidences of exactly 0 and 1), Brier score and AUROC on small cases with known answers. |
| `test_self_consistency.py` | The Consistency, Entropy and FSD baselines on hand-worked cases. |
| `test_evaluate_matches_notebook.py` | `scripts/evaluate.py` gives the same calibrated test confidences as the original analysis notebook (`recalc_results.ipynb`), whose functions are copied into the test. α has the opposite sign because the notebook wrote the sigmoid as σ(β(λ + α)), while the code follows the paper. |
| `test_load.py` | Reading Step 1 outputs: unreadable distracted answers are dropped, samples with no answers are removed, and both the new and the older output file names are found. |
| `test_data.py` | Every task has dev and test file names, CSV and JSON-lines files are read correctly, and the fixed ContractNLI and GSM8K subsamples (seed 43) pick the same rows as the original code. |
| `test_app.py` | `app.py --help` runs without a GPU or the GPU libraries, and the distractor flags map to the output file names (`assertion`, `all`, ...). |
| `test_scripts.py` | `scripts/check_data.py` reports missing and changed files, and `scripts/make_tables.py` writes its CSV and Markdown tables. |

The tests check that the code runs and computes what the paper describes. They cannot check the paper's numbers, which need the real models.

---

## Main results

ECE ×10² (lower is better), averaged over the seven benchmarks (Table 1 of the paper):

| Method | Llama-3.1 8B | Qwen3 8B |
|---|---|---|
| Vanilla | 15.18 | 26.26 |
| Temperature Scaling | 7.42 | 24.13 |
| Self-Consistency | 18.65 | 26.08 |
| Entropy | 25.31 | 25.40 |
| FSD | 20.49 | 25.78 |
| **CaliDist (As.)** | 4.37 | **3.77** |
| **CaliDist (Pr.)** | **4.08** | 5.19 |
| **CaliDist (Sa.)** | 4.49 | 4.37 |

See the paper for per-dataset numbers, verbalized-confidence results, API models, and ablations.

---

## Citation

```bibtex
@InProceedings{pmlr-v306-jawad26a,
  title     = {{C}ali{D}ist: Calibrating Large Language Models via Behavioral Robustness to Distraction},
  author    = {Jawad, Mohammad Anas and Caragea, Cornelia},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {50921--50944},
  year      = {2026},
  editor    = {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  month     = {06--11 Jul},
  publisher = {PMLR},
  pdf       = {https://raw.githubusercontent.com/mlresearch/v306/main/assets/jawad26a/jawad26a.pdf},
  url       = {https://proceedings.mlr.press/v306/jawad26a.html},
}
```

## License

The code is released under the [MIT License](LICENSE). The dataset splits in `datasets/` keep the licenses of their original datasets.

## Contact

Questions and issues: open a GitHub issue or email Mohammad Anas Jawad (mjawad4@uic.edu).
