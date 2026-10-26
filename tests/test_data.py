"""Dataset files and the fixed subsamples."""
import pandas as pd

from calidist.config import SAMPLE_SEED, TASKS
from calidist.data import apply_sample_size, get_split_path, load_split


def test_every_task_has_dev_and_test_files():
    for task_name, task_config in TASKS.items():
        assert task_config["dev_file"]
        assert task_config["test_file"]
        assert task_config["file_format"] in ["csv", "jsonl"]
        if task_config["file_format"] == "csv":
            assert "separator" in task_config, task_name


def test_split_paths():
    assert get_split_path("datasets", "mnli", "dev").replace("\\", "/") == "datasets/mnli_dev.tsv"
    assert get_split_path("datasets", "mnli", "test").replace("\\", "/") == "datasets/mnli.tsv"


def make_cnli_data():
    rows = []
    for number in range(900):
        rows.append({"doc_id": number, "hypothesis_id": number % 17, "full_contract_text": "c",
                     "hypothesis_text": "h", "label": ["NotMentioned", "Entailment", "Contradiction"][number % 3]})
    return pd.DataFrame(rows)


def test_cnli_subsample_matches_the_original_app():
    df_data = make_cnli_data()
    # The expression the original app.py used
    expected = df_data.groupby("label", group_keys=False).apply(
        lambda x: x.sample(min(len(x), 200 // df_data["label"].nunique()), random_state=43)
    ).reset_index(drop=True)
    sampled = apply_sample_size(df_data, "cnli", "test")
    assert sampled["doc_id"].tolist() == expected["doc_id"].tolist()
    assert len(sampled) == 198


def test_gsm8k_test_subsample_matches_the_original_app():
    df_data = pd.DataFrame({"question": [f"q{n}" for n in range(1000)], "options": [[]] * 1000,
                            "gold_label": [0] * 1000})
    expected = df_data.sample(n=250, random_state=SAMPLE_SEED).reset_index(drop=True)
    sampled = apply_sample_size(df_data, "gsm8k", "test")
    assert sampled["question"].tolist() == expected["question"].tolist()
    # The dev split is used whole
    assert len(apply_sample_size(df_data, "gsm8k", "dev")) == 1000


def test_load_split_reads_jsonl_and_csv(tmp_path):
    (tmp_path / "csqa_dev.json").write_text('{"id": "a", "stem": "q", "options": ["x"], "answerKey": "A"}\n')
    assert len(load_split(str(tmp_path), "csqa", "dev")) == 1
    (tmp_path / "mscinli.csv").write_text("id;sentence1;sentence2;label\n1;a;b;neutral\n")
    df_data = load_split(str(tmp_path), "mscinli", "test")
    assert df_data.at[0, "label"] == "neutral"
