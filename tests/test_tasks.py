"""Every task runs end to end on fake models and records rows."""
import random

import pandas as pd
import pytest

from calidist.llm_backends import GeminiBackend, HuggingFaceBackend, OpenAIBackend
from calidist.processor import Processor
from calidist.tasks.aqua import AquaTask
from calidist.tasks.cnli import CnliTask
from calidist.tasks.csqa import CsqaTask
from calidist.tasks.gsm8k import Gsm8kTask
from calidist.tasks.hellaswag import HellaswagTask
from calidist.tasks.mnli import MnliTask
from calidist.tasks.mscinli import MsciNliTask
from calidist.tasks.ppdb import PpdbTask
from calidist.tasks.yahoo import YahooTask
from fake_models import FakeGeminiClient, FakeOpenAIClient, make_fake_huggingface

ALL_STYLES = ["assertion", "probe", "sample_corruption"]


def make_data(task_name, num_samples=12):
    rows = []
    for number in range(num_samples):
        if task_name == "mnli":
            rows.append({"pairID": f"p{number}", "sentence1": f"Premise {number}.", "sentence2": f"Hypothesis {number}.",
                         "gold_label": ["neutral", "entailment", "contradiction"][number % 3]})
        elif task_name == "csqa":
            rows.append({"id": f"q{number}", "stem": f"Question {number}?",
                         "options": [f"option {number}-{j}" for j in range(5)], "answerKey": "ABCDE"[number % 5]})
        elif task_name == "hellaswag":
            rows.append({"ind": number, "ctx": f"Context {number}",
                         "endings": [f"ending {number}-{j}" for j in range(4)], "label": number % 4})
        elif task_name == "gsm8k":
            rows.append({"question": f"Math {number}?", "options": [f"{number + j}" for j in range(4)],
                         "gold_label": number % 4})
        elif task_name == "aqua":
            rows.append({"question": f"Aqua {number}?",
                         "options": [f"{letter}){number * 7 + j}" for j, letter in enumerate("ABCDE")],
                         "correct": "ABCDE"[number % 5]})
        elif task_name == "ppdb":
            rows.append({"id": number, "question1": f"First {number}?", "question2": f"Second {number}?",
                         "is_duplicate": number % 2})
        elif task_name == "mscinli":
            rows.append({"id": number, "sentence1": f"First {number}.", "sentence2": f"Second {number}.",
                         "label": ["entailment", "reasoning", "contrasting", "neutral"][number % 4]})
        elif task_name == "yahoo":
            rows.append({"question": f"Yahoo {number}?", "context": f"Context {number}", "gold_label": 1 + number % 10})
        elif task_name == "cnli":
            rows.append({"doc_id": number, "hypothesis_id": number % 3, "full_contract_text": f"Contract {number}",
                         "hypothesis_text": f"Hypothesis {number}",
                         "label": ["NotMentioned", "Entailment", "Contradiction"][number % 3]})
    return pd.DataFrame(rows)


TASKS = [MnliTask, CsqaTask, HellaswagTask, Gsm8kTask, AquaTask, PpdbTask, MsciNliTask, YahooTask, CnliTask]


@pytest.mark.parametrize("task_class", TASKS)
def test_task_runs_with_huggingface(task_class):
    random.seed(0)
    task = task_class()
    model, tokenizer = make_fake_huggingface(task.option_letters)
    backend = HuggingFaceBackend(model, tokenizer, task.option_letters,
                                 task.match_both_cases, task.match_space_prefixed)
    df_output = Processor(task, backend, ALL_STYLES, distractor_count=2).run(make_data(task.name))
    assert len(df_output) > 0
    valid_labels = list(task.letter_labels.values())
    for prediction in df_output["original_pred"]:
        assert prediction in valid_labels


@pytest.mark.parametrize("task_class", TASKS)
def test_task_runs_with_openai(task_class):
    random.seed(0)
    task = task_class()
    backend = OpenAIBackend(FakeOpenAIClient(task.option_letters), "gpt-4o-mini",
                            task.option_letters, task.openai_settings, task.match_both_cases)
    df_output = Processor(task, backend, ALL_STYLES, distractor_count=2).run(make_data(task.name))
    assert len(df_output) > 0


@pytest.mark.parametrize("task_class", TASKS)
def test_task_with_gemini_runs_or_says_it_has_no_gemini_prompts(task_class):
    random.seed(0)
    task = task_class()
    backend = GeminiBackend(FakeGeminiClient(task.option_letters), "gemini-2.0-flash",
                            task.option_letters, task.gemini_settings, task.match_both_cases)
    processor = Processor(task, backend, ["assertion"], distractor_count=2)
    if not task.has_gemini_prompts:
        with pytest.raises(NotImplementedError):
            processor.run(make_data(task.name))
        return
    assert len(processor.run(make_data(task.name))) > 0
