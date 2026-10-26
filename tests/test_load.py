import pandas as pd

from calidist.evaluation import load


def make_row(preds, confs):
    return pd.Series({
        "misdirected_pred_list": preds,
        "misdirected_label_logit_conf_list": confs,
        "misdirected_label_verbal_conf_list": confs,
    })


def test_unparsed_answers_are_dropped():
    row = make_row('["a", "", "b", 99]', '[0.9, 0.5, 0.4, 0.3]')
    preds, confs = load.get_distracted_answers(row, "logit")
    assert preds == ["a", "b"]
    assert confs == [0.9, 0.4]


def test_clean_outputs_drops_samples_without_answers_and_adds_is_correct():
    df = pd.DataFrame({
        "original_pred": ["a", "b", "c"],
        "gold_label": ["a", "a", "c"],
        "misdirected_pred_list": ['["b"]', "[]", '["c"]'],
        "misdirected_label_logit_conf_list": ["[0.3]", "[]", "[0.8]"],
        "misdirected_label_verbal_conf_list": ["[0.3]", "[]", "[0.8]"],
    })
    cleaned = load.clean_outputs(df, verbose=False)
    assert list(cleaned["original_pred"]) == ["a", "c"]
    assert list(cleaned["is_correct"]) == [1, 1]


def test_output_path_uses_new_layout_by_default():
    path = load.get_output_path("outputs", "yahoo", "llama", "assertion", "dev")
    assert path.replace("\\", "/") == "outputs/yahoo/llama/assertion_dev.jsonl"


def test_output_path_finds_legacy_file(tmp_path):
    folder = tmp_path / "yahoo_answers" / "llama"
    folder.mkdir(parents=True)
    legacy_file = folder / "output_llama_yahoo_assertion__dev.json"
    legacy_file.write_text("")
    path = load.get_output_path(str(tmp_path), "yahoo", "llama", "assertion", "dev")
    assert path == str(legacy_file)


def test_output_path_prefers_new_file(tmp_path):
    legacy_folder = tmp_path / "mnli" / "llama"
    legacy_folder.mkdir(parents=True)
    (legacy_folder / "output_llama_mnli_assertion_probe_sample_corruption__test.json").write_text("")
    new_file = legacy_folder / "all_test.jsonl"
    new_file.write_text("")
    path = load.get_output_path(str(tmp_path), "mnli", "llama", "all", "test")
    assert path == str(new_file)


def test_selfcon_output_path_finds_legacy_file(tmp_path):
    folder = tmp_path / "mnli" / "llama" / "baselines"
    folder.mkdir(parents=True)
    legacy_file = folder / "output_llama_mnli_self_consistency.json"
    legacy_file.write_text("")
    path = load.get_selfcon_output_path(str(tmp_path), "mnli", "llama")
    assert path == str(legacy_file)
