"""
One class per kind of model: Hugging Face, OpenAI and Gemini.

Each backend has one method, ask(prompt, mode, max_new_tokens), which sends
one prompt to the model and returns a ModelReply: the reply text, the first
option letter found in the reply, and the probability of the token holding
that letter. The mode picks the generation settings:

    "original"    the prompt without a distractor (greedy)
    "distracted"  a prompt with a distractor
    "selfcon"     sampled answers for the self-consistency baselines

The settings below are the ones used for the paper.
"""
import time
from dataclasses import dataclass, field

import numpy as np
from google.genai.types import GenerateContentConfig

MODES = ["original", "distracted", "selfcon"]

# Hugging Face sampling settings for the self-consistency baselines
HF_SELFCON_TOP_K = 50
HF_SELFCON_TOP_P = 0.95

# System instruction the MSciNLI and CNLI Gemini runs used
GEMINI_SYSTEM_INSTRUCTION = (
    "You are a helpful, respectful and honest assistant. Always follow the instructions "
    "provided and answer honestly. Follow the format shown in the examples carefully and "
    "do not add any additional information."
)

# OpenAI and Gemini settings for each mode. A task can replace them
# (Task.openai_settings, Task.gemini_settings) where its paper runs used others.
OPENAI_SETTINGS = {
    "original": {"top_logprobs": 5},
    "distracted": {},
    "selfcon": {"temperature": 1.5, "top_logprobs": 4},
}
GEMINI_SETTINGS = {
    "original": {"logprobs": 5, "temperature": 0},
    "distracted": {"temperature": 1},
    "selfcon": {"logprobs": 5, "temperature": 1.5},
}


# API calls refused for rate limiting (HTTP 429) are tried again after a pause
RATE_LIMIT_RETRIES = 10
RATE_LIMIT_PAUSE_SECONDS = 2


@dataclass
class ModelReply:
    text: str
    # Option letter found in the reply, as written in the task's option list
    # (for example "a"), or None when the reply holds no option letter
    letter: object = None
    # Probability of the token that holds the letter
    probability: float = 0.0
    # Hugging Face only: logits of every option letter at that token
    letter_logits: list = field(default_factory=list)


def round_to_4_significant_digits(value):
    """The paper's code stored token probabilities with 4 significant digits."""
    return float(f"{value:.4}")


def is_rate_limit_error(error):
    return "429" in str(error)


def call_with_retry(api_call, **arguments):
    """Run api_call(**arguments), pausing and trying again when the API says 429."""
    attempt = 1
    while True:
        try:
            return api_call(**arguments)
        except Exception as error:
            if not is_rate_limit_error(error) or attempt >= RATE_LIMIT_RETRIES:
                raise
            time.sleep(RATE_LIMIT_PAUSE_SECONDS * attempt)
            attempt += 1


def get_letter_token_variants(letter, include_space_prefixed):
    """
    Ways a tokenizer may write an option letter: a, (a, a), (a) and, when
    include_space_prefixed is True, " a" (written "Ġa" in the vocabulary).
    """
    variants = [letter, f"({letter}", f"{letter})", f"({letter})"]
    if include_space_prefixed:
        variants.append(f"Ġ{letter}")
    return variants


class HuggingFaceBackend:
    """A local model loaded with transformers."""

    name = "huggingface"

    def __init__(self, model, tokenizer, option_letters, match_both_cases=True,
                 match_space_prefixed=True):
        """
        option_letters: the task's option letters, for example ["a", "b", "c"].
        match_both_cases: also accept the other case of each letter ("A" for "a").
        match_space_prefixed: also accept the token " a" (a letter after a space).
        """
        self.model = model
        self.tokenizer = tokenizer
        self.option_letters = option_letters

        vocab = tokenizer.get_vocab()

        # Token ids that count as each option letter
        self.letter_token_ids = {}
        for letter in option_letters:
            spellings = [letter]
            if match_both_cases:
                if letter.lower() != letter:
                    spellings.append(letter.lower())
                if letter.upper() != letter:
                    spellings.append(letter.upper())
            token_ids = []
            for spelling in spellings:
                for variant in get_letter_token_variants(spelling, match_space_prefixed):
                    token_id = vocab.get(variant)
                    if token_id is not None:
                        token_ids.append(token_id)
            self.letter_token_ids[letter] = token_ids

        # Token id of each bare letter, for the logits saved for temperature scaling
        self.logit_token_ids = []
        for letter in option_letters:
            token_id = vocab.get(letter)
            if token_id is not None:
                self.logit_token_ids.append(token_id)

    def ask(self, prompt, mode, max_new_tokens):
        """prompt is a list of chat messages."""
        text_prompt = self.tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.tokenizer([text_prompt], return_tensors="pt").to(self.model.device)

        if mode == "selfcon":
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, return_dict_in_generate=True,
                output_scores=True, num_beams=1, do_sample=True,
                top_k=HF_SELFCON_TOP_K, top_p=HF_SELFCON_TOP_P,
            )
        else:
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, return_dict_in_generate=True,
                output_scores=True, num_beams=1, do_sample=False,
            )
        transition_scores = self.model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        )

        input_length = inputs.input_ids.shape[1]
        generated_tokens = outputs.sequences[0][input_length:]
        reply = ModelReply(text=self.tokenizer.decode(generated_tokens, skip_special_tokens=True))

        # The first generated token that is an option letter holds the answer
        position = 0
        for token, score in zip(generated_tokens, transition_scores[0]):
            letter = self.find_letter(token)
            if letter is not None:
                reply.letter = letter
                reply.probability = round_to_4_significant_digits(np.exp(score.cpu().numpy()))
                reply.letter_logits = self.get_letter_logits(outputs.scores[position])
                break
            position += 1
        return reply

    def find_letter(self, token):
        for letter in self.option_letters:
            if token in self.letter_token_ids[letter]:
                return letter
        return None

    def get_letter_logits(self, scores_at_position):
        logits = []
        for token_id in self.logit_token_ids:
            logits.append(scores_at_position[0][token_id].item())
        return logits


class OpenAIBackend:
    """An OpenAI chat model, for example gpt-4o-mini."""

    name = "openai"

    def __init__(self, client, model_id, option_letters, settings=None, match_both_cases=True):
        """match_both_cases: also accept the other case of each letter ("A" for "a")."""
        self.client = client
        self.model_id = model_id
        self.option_letters = option_letters
        self.match_both_cases = match_both_cases
        self.settings = OPENAI_SETTINGS
        if settings is not None:
            self.settings = settings

    def ask(self, prompt, mode, max_new_tokens=None):
        """prompt is a list of chat messages. max_new_tokens is not used."""
        settings = self.settings[mode]
        response = call_with_retry(
            self.client.chat.completions.create,
            model=self.model_id, messages=prompt, logprobs=True, **settings
        )
        choice = response.choices[0]
        reply = ModelReply(text=choice.message.content)

        # The first token that is an option letter holds the answer
        for token_info in choice.logprobs.content:
            letter = find_letter_in_text_token(token_info.token, self.option_letters, self.match_both_cases)
            if letter is not None:
                reply.letter = letter
                reply.probability = float(np.exp(token_info.logprob))
                break
        return reply


class GeminiBackend:
    """A Gemini model through the google-genai client."""

    name = "gemini"

    def __init__(self, client, model_id, option_letters, settings=None, match_both_cases=True):
        """match_both_cases: also accept the other case of each letter ("A" for "a")."""
        self.client = client
        self.model_id = model_id
        self.option_letters = option_letters
        self.match_both_cases = match_both_cases
        self.settings = GEMINI_SETTINGS
        if settings is not None:
            self.settings = settings

    def ask(self, prompt, mode, max_new_tokens=None):
        """prompt is the text Gemini receives. max_new_tokens is not used."""
        settings = self.settings[mode]
        response = call_with_retry(
            self.client.models.generate_content,
            model=self.model_id,
            contents=prompt,
            config=GenerateContentConfig(response_logprobs=True, **settings),
        )
        reply = ModelReply(text=response.text)

        # Gemini replies end with the answer, so the LAST option letter holds it
        chosen_candidates = response.candidates[0].logprobs_result.chosen_candidates
        for candidate in reversed(chosen_candidates):
            letter = find_letter_in_text_token(candidate.token, self.option_letters, self.match_both_cases)
            if letter is not None:
                reply.letter = letter
                reply.probability = float(np.exp(candidate.log_probability))
                break
        return reply


def find_letter_in_text_token(token_text, option_letters, match_both_cases=True):
    """
    The option letter a token spells, or None. With match_both_cases the
    token may be in either case; without it, it must match the letter exactly.
    """
    for letter in option_letters:
        if token_text == letter:
            return letter
        if match_both_cases and token_text.lower() == letter.lower():
            return letter
    return None
