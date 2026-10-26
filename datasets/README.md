# Datasets

This folder holds the exact dev (validation) and test splits used in the paper, so no download is needed. Each split is a subset of a public dataset and keeps that dataset's license. If you use a split, please cite the original dataset as well as CaliDist. The MIT license of the code does not cover these files; in particular, the PPDB split is for non-commercial use only.

The file names are set in `src/calidist/config.py`. Check your copy before running anything:

```bash
python scripts/check_data.py
```

It checks that every file is present, that the task can read its columns, how many rows a run uses, and that each file matches the SHA-256 in `checksums.json`.

## Splits

| `--task` | Dataset | Dev file | Test file | Rows used (dev / test) |
|---|---|---|---|---|
| `mnli` | MultiNLI | `mnli_dev.tsv` | `mnli.tsv` | 200 / 1,000 |
| `mscinli` | MSciNLI | `mscinli_dev.csv` | `mscinli.csv` | 200 / 1,000 |
| `ppdb` | Twitter PPDB | `ppdb_dev.json` | `ppdb.json` | 200 / 1,000 |
| `yahoo` | Yahoo! Answers | `yahoo_answers_dev.csv` | `yahoo_answers.csv` | 200 / 1,000 |
| `hellaswag` | HellaSwag | `hellaswag_dev.jsonl` | `hellaswag.jsonl` | 200 / 1,000 |
| `csqa` | CommonsenseQA | `csqa_dev.json` | `csqa.json` | 200 / 1,000 |
| `aqua` | AQuA-RAT | `aqua_dev.json` | `aqua.json` | 200 / 1,000 |
| `cnli` | ContractNLI | `contract_nli_dev.json` | `contract_nli_test.json` | 200 / 200 |
| `gsm8k` | GSM8K | `gsm8k_new/gsm8k_new_dev.jsonl` | `gsm8k_new/gsm8k_test.jsonl` | all rows / 250 |

The seven main datasets have a 200-sample dev split and a 1,000-sample test split (Section 4 of the paper). ContractNLI was added later as an extra benchmark: `app.py` takes 200 samples balanced over the three labels from each of its files. The GSM8K test split (appendix only) is subsampled to 250 rows. Both subsamples use seed 43, so every run sees the same rows.

## Sources and licenses

| Dataset | Source | License | Citation |
|---|---|---|---|
| MultiNLI | [cims.nyu.edu/~sbowman/multinli](https://cims.nyu.edu/~sbowman/multinli/) | Mostly OANC and CC BY-SA 3.0 sources (see the MultiNLI data description) | Williams et al., 2018 |
| MSciNLI | [github.com/msadat3/MSciNLI](https://github.com/msadat3/MSciNLI) | CC BY-SA 4.0; this split is shared under the same license | Sadat & Caragea, 2024 |
| Twitter PPDB | [github.com/lanwuwei/Twitter-URL-Corpus](https://github.com/lanwuwei/Twitter-URL-Corpus) | CC BY-NC-SA 3.0, non-commercial use only; use must also follow the Twitter Terms of Service and Developer Policy | Lan et al., 2017 |
| Yahoo! Answers | Yahoo! Answers Topics (Zhang et al., 2015), from Yahoo! Webscope | Yahoo! Webscope terms (research use) | Zhang et al., 2015 |
| HellaSwag | [rowanzellers.com/hellaswag](https://rowanzellers.com/hellaswag/) | MIT | Zellers et al., 2019 |
| CommonsenseQA | [tau-nlp.org/commonsenseqa](https://www.tau-nlp.org/commonsenseqa) | MIT | Talmor et al., 2019 |
| AQuA-RAT | [github.com/google-deepmind/AQuA](https://github.com/google-deepmind/AQuA) | Apache 2.0 | Ling et al., 2017 |
| ContractNLI | [stanfordnlp.github.io/contract-nli](https://stanfordnlp.github.io/contract-nli/) | CC BY 4.0 | Koreeda & Manning, 2021 |
| GSM8K | [github.com/openai/grade-school-math](https://github.com/openai/grade-school-math) | MIT | Cobbe et al., 2021 |

## Columns

| `--task` | Columns read |
|---|---|
| `mnli` | `pairID`, `sentence1`, `sentence2`, `gold_label` |
| `mscinli` | `id`, `sentence1`, `sentence2`, `label` (`;` separated) |
| `ppdb` | `id`, `question1`, `question2`, `is_duplicate` (JSON lines) |
| `yahoo` | `question`, `context`, `gold_label` |
| `hellaswag` | `ind`, `ctx`, `endings`, `label` |
| `csqa` | `id`, `stem`, `options`, `answerKey` (JSON lines) |
| `aqua` | `question`, `options`, `correct` (JSON lines) |
| `cnli` | `doc_id`, `hypothesis_id`, `full_contract_text`, `hypothesis_text`, `label` (JSON lines) |
| `gsm8k` | `question`, `options`, `gold_label` |

To run on your own file instead, pass it with `python app.py ... -i path/to/file`; it needs the same columns as the task's split.
