"""The backends find the answer letter and its probability in each kind of reply."""
from types import SimpleNamespace

import numpy as np

from calidist.llm_backends import (GeminiBackend, HuggingFaceBackend, OpenAIBackend,
                                   find_letter_in_text_token, round_to_4_significant_digits)
from fake_models import FakeGeminiClient, FakeOpenAIClient, make_fake_huggingface

PROMPT = [{"role": "user", "content": "Which option is true?"}]


def test_round_to_4_significant_digits():
    assert round_to_4_significant_digits(0.123456) == 0.1235
    assert round_to_4_significant_digits(0.98765) == 0.9877


def test_find_letter_in_text_token_ignores_case():
    assert find_letter_in_text_token("B", ["a", "b"]) == "b"
    assert find_letter_in_text_token("A", ["A", "B"]) == "A"
    assert find_letter_in_text_token("c", ["a", "b"]) is None


def test_find_letter_in_text_token_can_require_the_exact_case():
    # Yahoo: the word "I" must not be read as option (i)
    assert find_letter_in_text_token("I", ["h", "i", "j"], match_both_cases=False) is None
    assert find_letter_in_text_token("i", ["h", "i", "j"], match_both_cases=False) == "i"
    # AQuA: options are uppercase
    assert find_letter_in_text_token("b", ["A", "B"], match_both_cases=False) is None


def test_openai_skips_the_word_i_for_lowercase_only_tasks():
    letters = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    content = [
        SimpleNamespace(token="I", logprob=-0.1),
        SimpleNamespace(token=" think", logprob=-0.2),
        SimpleNamespace(token="(", logprob=-0.3),
        SimpleNamespace(token="c", logprob=-0.4),
    ]
    choice = SimpleNamespace(message=SimpleNamespace(content="I think (c)"),
                             logprobs=SimpleNamespace(content=content))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **arguments: SimpleNamespace(choices=[choice]))))
    backend = OpenAIBackend(client, "gpt-4o-mini", letters, match_both_cases=False)
    assert backend.ask([{"role": "user", "content": "q"}], "original").letter == "c"


def test_huggingface_letter_tokens_cover_both_cases():
    model, tokenizer = make_fake_huggingface(["a", "b", "c"])
    backend = HuggingFaceBackend(model, tokenizer, ["a", "b", "c"])
    vocab = tokenizer.get_vocab()
    assert vocab["(a)"] in backend.letter_token_ids["a"]
    assert vocab["(A)"] in backend.letter_token_ids["a"]
    assert vocab["d"] not in backend.letter_token_ids["a"]
    assert backend.logit_token_ids == [vocab["a"], vocab["b"], vocab["c"]]


def test_huggingface_uppercase_only():
    model, tokenizer = make_fake_huggingface(["A", "B"])
    backend = HuggingFaceBackend(model, tokenizer, ["A", "B"], match_both_cases=False)
    vocab = tokenizer.get_vocab()
    assert vocab["(A)"] in backend.letter_token_ids["A"]
    assert vocab["(a)"] not in backend.letter_token_ids["A"]


def test_huggingface_reply_has_letter_probability_and_logits():
    model, tokenizer = make_fake_huggingface(["a", "b", "c"])
    backend = HuggingFaceBackend(model, tokenizer, ["a", "b", "c"])
    found_letter = False
    for number in range(20):
        prompt = [{"role": "user", "content": f"Question {number}"}]
        reply = backend.ask(prompt, "original", max_new_tokens=10)
        if reply.letter is None:
            assert reply.letter_logits == []
            continue
        found_letter = True
        assert f"({reply.letter})" in reply.text
        assert 0 < reply.probability <= 1
        assert len(reply.letter_logits) == 3
    assert found_letter


def test_openai_takes_first_letter_and_mode_settings():
    client = FakeOpenAIClient(["a", "b", "c"])
    backend = OpenAIBackend(client, "gpt-4o-mini", ["a", "b", "c"])
    reply = None
    for number in range(20):
        reply = backend.ask([{"role": "user", "content": f"Question {number}"}], "selfcon")
        if reply.letter is not None:
            break
    assert reply.letter in ["a", "b", "c"]
    # "(", letter, ")" are tokens 4 to 6, so the letter is token 5
    assert np.isclose(reply.probability, np.exp(-0.5))
    assert client.calls[-1]["settings"] == {"temperature": 1.5, "top_logprobs": 4}


def test_gemini_takes_last_letter_and_mode_settings():
    client = FakeGeminiClient(["a", "b", "c"])
    backend = GeminiBackend(client, "gemini-2.0-flash", ["a", "b", "c"])
    reply = None
    for number in range(20):
        reply = backend.ask(f"Question {number}", "original")
        if reply.letter is not None:
            break
    assert reply.letter in ["a", "b", "c"]
    assert np.isclose(reply.probability, np.exp(-0.8))
    config = client.calls[-1]["config"]
    assert config.temperature == 0
    assert config.logprobs == 5
    assert client.calls[-1]["model"] == "gemini-2.0-flash"


def test_rate_limited_call_is_tried_again(monkeypatch):
    from calidist import llm_backends
    monkeypatch.setattr(llm_backends.time, "sleep", lambda seconds: None)
    attempts = []

    def flaky_call(value):
        attempts.append(value)
        if len(attempts) < 3:
            raise RuntimeError("Error code: 429 - rate limit")
        return value * 2

    assert llm_backends.call_with_retry(flaky_call, value=4) == 8
    assert len(attempts) == 3


def test_other_errors_are_not_retried():
    from calidist import llm_backends
    import pytest

    def broken_call():
        raise ValueError("bad request")

    with pytest.raises(ValueError):
        llm_backends.call_with_retry(broken_call)
