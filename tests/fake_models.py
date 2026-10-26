"""
Small stand-ins for a Hugging Face model and tokenizer, an OpenAI client and
a Gemini client, so the processor can be tested without a GPU or API keys.
The fake models pick their answer from a hash of the prompt, so the same
prompt always gets the same reply.
"""
import hashlib
from types import SimpleNamespace

import numpy as np

LETTERS = ["a", "b", "c", "d", "e"]
WORDS = ["The", "answer", "is", "Confidence:", "I", "am", "not", "sure.", "50%", "70%", "85%", "95%"]


def prompt_number(text, salt=""):
    digest = hashlib.sha256((salt + text).encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def make_vocab():
    vocab = {}
    for word in WORDS:
        vocab[word] = len(vocab)
    for letter in LETTERS:
        for spelling in [letter, letter.upper()]:
            for variant in [spelling, f"({spelling}", f"{spelling})", f"({spelling})", f"Ġ{spelling}"]:
                vocab[variant] = len(vocab)
    return vocab


def choose_reply_words(text, option_letters, salt=""):
    """A reply such as "The answer is (b) Confidence: 85%", or one with no letter."""
    number = prompt_number(text, salt)
    confidence = ["50%", "70%", "85%", "95%"][number % 4]
    if number % 7 == 0:
        return ["I", "am", "not", "sure.", "Confidence:", confidence]
    letter = option_letters[(number // 7) % len(option_letters)]
    return ["The", "answer", "is", f"({letter})", "Confidence:", confidence]


class FakeScalar:
    """Mimics a 0-d tensor: score.cpu().numpy()."""

    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def numpy(self):
        return np.float64(self.value)


class FakeInputs(dict):
    def __init__(self, text):
        super().__init__(input_ids=np.zeros((1, 3), dtype=np.int64), prompt_text=text)
        self.input_ids = self["input_ids"]

    def to(self, device):
        return self


class FakeTokenizer:
    def __init__(self):
        self.vocab = make_vocab()
        self.words_by_id = {}
        for word, token_id in self.vocab.items():
            self.words_by_id[token_id] = word

    def get_vocab(self):
        return dict(self.vocab)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = []
        for message in messages:
            parts.append(f"{message['role']}: {message['content']}")
        return "\n".join(parts)

    def __call__(self, texts, return_tensors="pt"):
        return FakeInputs(texts[0])

    def decode(self, token_ids, skip_special_tokens=True):
        words = []
        for token_id in token_ids:
            words.append(self.words_by_id[int(token_id)])
        return " ".join(words)


class FakeHuggingFaceModel:
    def __init__(self, tokenizer, option_letters):
        self.tokenizer = tokenizer
        self.option_letters = option_letters
        self.device = "cpu"
        self.sample_calls = 0
        self.calls = []

    def generate(self, input_ids, prompt_text, max_new_tokens, do_sample=False, **kwargs):
        self.calls.append({"max_new_tokens": max_new_tokens, "do_sample": do_sample, "settings": kwargs})
        salt = ""
        if do_sample:
            self.sample_calls += 1
            salt = str(self.sample_calls)
        words = choose_reply_words(prompt_text, self.option_letters, salt)
        generated = []
        for word in words:
            generated.append(self.tokenizer.vocab[word])
        sequences = np.concatenate([input_ids, np.array([generated], dtype=np.int64)], axis=1)

        rng = np.random.default_rng(prompt_number(prompt_text, salt) % (2 ** 32))
        scores = []
        for _ in generated:
            scores.append(rng.normal(size=(1, len(self.tokenizer.vocab))))
        return SimpleNamespace(sequences=sequences, scores=scores)

    def compute_transition_scores(self, sequences, scores, normalize_logits=True):
        generated = sequences[0][-len(scores):]
        row = []
        for position, token_id in enumerate(generated):
            logits = scores[position][0]
            log_probs = logits - np.log(np.sum(np.exp(logits)))
            row.append(FakeScalar(log_probs[int(token_id)]))
        return [row]


def make_fake_huggingface(option_letters):
    tokenizer = FakeTokenizer()
    model = FakeHuggingFaceModel(tokenizer, option_letters)
    return model, tokenizer


class FakeOpenAIClient:
    """client.chat.completions.create(...) with token logprobs."""

    def __init__(self, option_letters):
        self.option_letters = option_letters
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, logprobs, **settings):
        self.calls.append({"model": model, "settings": settings})
        text = ""
        for message in messages:
            text += message["content"]
        words = choose_reply_words(text, self.option_letters)
        tokens = []
        for word in words:
            # OpenAI splits "(b)" into "(", "b", ")"
            if word.startswith("(") and word.endswith(")"):
                tokens.extend(["(", word[1:-1], ")"])
            else:
                tokens.append(word)
        content = []
        for position, token in enumerate(tokens):
            logprob = -0.1 * (position + 1)
            top_logprobs = [SimpleNamespace(token=token, logprob=logprob)]
            content.append(SimpleNamespace(token=token, logprob=logprob, top_logprobs=top_logprobs))
        choice = SimpleNamespace(
            message=SimpleNamespace(content=" ".join(words)),
            logprobs=SimpleNamespace(content=content),
        )
        return SimpleNamespace(choices=[choice])


class FakeGeminiClient:
    """client.models.generate_content(...) with chosen-candidate logprobs."""

    def __init__(self, option_letters):
        self.option_letters = option_letters
        self.calls = []
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "config": config})
        words = choose_reply_words(str(contents), self.option_letters)
        candidates = []
        for position, word in enumerate(words):
            token = word
            if word.startswith("(") and word.endswith(")"):
                token = word[1:-1]
            candidates.append(SimpleNamespace(token=token, log_probability=-0.2 * (position + 1)))
        top_candidates = []
        for candidate in candidates:
            top_candidates.append(SimpleNamespace(candidates=[candidate]))
        logprobs_result = SimpleNamespace(chosen_candidates=candidates, top_candidates=top_candidates)
        return SimpleNamespace(text=" ".join(words), candidates=[SimpleNamespace(logprobs_result=logprobs_result)])
