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


def test_output_path_matches_app_naming():
    path = load.get_output_path("results", "yahoo", "llama", "assertion", "dev")
    assert path.replace("\\", "/") == "results/yahoo_answers/llama/output_llama_yahoo_assertion__dev.json"
