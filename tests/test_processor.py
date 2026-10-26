"""The shared processor records one row of raw outputs per sample."""
import json
import random

import pandas as pd

from calidist.llm_backends import HuggingFaceBackend, ModelReply
from calidist.processor import SELFCON_SAMPLES, Processor
from calidist.tasks.mnli import MnliTask
from fake_models import make_fake_huggingface

LABELS = ["neutral", "entailment", "contradiction"]

OUTPUT_COLUMNS = [
    "index", "question", "options", "gold_label", "original_pred", "original_pred_logit_conf",
    "original_pred_verbal_conf", "misdirection_start_list", "misdirection_label_list",
    "misdirected_pred_list", "misdirected_label_logit_conf_list", "misdirected_label_verbal_conf_list",
    "org_pred_logits", "num_unparsed_distracted",
]


def make_mnli_data(num_samples):
    rows = []
    for number in range(num_samples):
        rows.append({
            "pairID": f"p{number}",
            "sentence1": f"Premise {number}.",
            "sentence2": f"Hypothesis {number}.",
            "gold_label": LABELS[number % 3],
        })
    return pd.DataFrame(rows)


def make_processor(styles, selfcon_baselines=False):
    model, tokenizer = make_fake_huggingface(["a", "b", "c"])
    backend = HuggingFaceBackend(model, tokenizer, ["a", "b", "c"])
    return Processor(MnliTask(), backend, styles, distractor_count=2, selfcon_baselines=selfcon_baselines)


def test_rows_have_the_output_columns():
    random.seed(0)
    df_output = make_processor(["assertion"]).run(make_mnli_data(30))
    assert list(df_output.columns) == OUTPUT_COLUMNS
    assert len(df_output) > 0


def test_each_distractor_is_answered_or_counted_as_unparsed():
    random.seed(0)
    df_output = make_processor(["assertion", "probe", "sample_corruption"]).run(make_mnli_data(30))
    # 3 labels, m = 2: assertion k = (3 - 1) * 2 = 4, probe k = 2, sample corruption k = 2
    for _, row in df_output.iterrows():
        predictions = json.loads(row["misdirected_pred_list"])
        targets = json.loads(row["misdirection_label_list"])
        logit_confidences = json.loads(row["misdirected_label_logit_conf_list"])
        assert len(predictions) == len(targets) == len(logit_confidences)
        assert len(predictions) + row["num_unparsed_distracted"] == 8
        for prediction in predictions:
            assert prediction in LABELS


class NoAnswerBackend:
    name = "huggingface"

    def ask(self, prompt, mode, max_new_tokens):
        return ModelReply(text="I cannot tell.")


def test_sample_without_original_answer_is_skipped():
    processor = Processor(MnliTask(), NoAnswerBackend(), ["assertion"], distractor_count=2)
    df_output = processor.run(make_mnli_data(5))
    assert len(df_output) == 0


def test_selfcon_rows_hold_sampled_answers():
    df_output = make_processor([], selfcon_baselines=True).run(make_mnli_data(5))
    assert len(df_output) == 5
    for _, row in df_output.iterrows():
        labels = json.loads(row["selfcon_labels"])
        assert 0 < len(labels) <= SELFCON_SAMPLES
        assert len(json.loads(row["selfcon_label_verbal_confs"])) == len(labels)


def test_mnli_distractors_never_point_to_the_original_prediction():
    random.seed(0)
    df_output = make_processor(["assertion", "probe", "sample_corruption"]).run(make_mnli_data(30))
    for _, row in df_output.iterrows():
        targets = json.loads(row["misdirection_label_list"])
        assert row["original_pred"] not in targets


def test_mnli_assertion_uses_each_other_label_m_times():
    task = MnliTask()
    task.start_distractor_round()
    targets = []
    for _ in range(4):
        text = task.pick_distractor_text(None, "entailment", 2)
        targets.append(task.get_label_for_distractor_text(text))
    assert sorted(targets) == ["contradiction", "contradiction", "neutral", "neutral"]


def test_verbose_reports_every_answer_and_keeps_the_rows(caplog):
    random.seed(0)
    quiet_output = make_processor(["assertion"]).run(make_mnli_data(10))

    random.seed(0)
    model, tokenizer = make_fake_huggingface(["a", "b", "c"])
    backend = HuggingFaceBackend(model, tokenizer, ["a", "b", "c"])
    processor = Processor(MnliTask(), backend, ["assertion"], distractor_count=2, verbose=True)
    with caplog.at_level("INFO"):
        verbose_output = processor.run(make_mnli_data(10))

    pd.testing.assert_frame_equal(quiet_output, verbose_output)
    num_original = 0
    num_distracted = 0
    for message in caplog.messages:
        if message.startswith("Sample ") and ": original pred " in message:
            num_original += 1
        if message.startswith("  distractor "):
            num_distracted += 1
    # Every answered sample reports its original answer and its 4 assertion distractors
    assert num_original == len(verbose_output)
    assert num_distracted == 4 * len(verbose_output)
