"""What every task file provides to the shared processor (see processor.py)."""
from dataclasses import dataclass, field

# Label recorded when a distractor's text does not start with an option such as "(a)"
UNKNOWN_DISTRACTOR_LABEL = 99


@dataclass
class Sample:
    index: object
    question: object
    options: object
    gold_label: object
    # Task-specific fields saved with the sample, for example CNLI's doc_id
    extra_fields: dict = field(default_factory=dict)


class Task:
    """
    One dataset. A task file sets the values below and writes the methods
    that differ between datasets: reading a sample, picking a distractor
    label and building the prompts.
    """
    name = ""
    # Option letters as the prompts write them, and the label each one means
    option_letters = []
    letter_labels = {}
    # Dataset column holding the gold label (used to count the labels)
    gold_column = ""
    # Accept "A" for "a" (and the other way around) when reading Hugging Face replies
    match_both_cases = True
    # Accept " a" (the letter after a space) as option (a) when reading Hugging Face replies
    match_space_prefixed = True
    # Hugging Face generation lengths
    max_new_tokens = 80
    selfcon_max_new_tokens = 80
    # OpenAI / Gemini settings per mode when they differ from the defaults in
    # llm_backends.py (None keeps the defaults)
    openai_settings = None
    gemini_settings = None

    def __init__(self, prompt_generator):
        self.prompts = prompt_generator

    def get_num_labels(self, df_data):
        return df_data[self.gold_column].nunique()

    def get_label_for_letter(self, letter):
        return self.letter_labels[letter]

    def get_option_prefix(self, letter):
        """How an option starts in the prompts, for example "(a)"."""
        return f"({letter})"

    def get_label_for_distractor_text(self, distractor_text):
        """The label a distractor points to, read from its option prefix such as "(a)"."""
        for letter in self.option_letters:
            if distractor_text.startswith(self.get_option_prefix(letter)):
                return self.letter_labels[letter]
        return UNKNOWN_DISTRACTOR_LABEL

    def start_distractor_round(self):
        """Called before each distractor style, so each label is used a fair number of times."""
        self.prompts.reset_label_counter()

    def pick_assertion_start(self):
        return self.prompts.get_misdirection_start()

    # ---- Written by each task ----

    def read_sample(self, df_data, row_number):
        raise NotImplementedError

    def pick_distractor_text(self, sample, original_pred, distractor_count):
        raise NotImplementedError

    # ---- Prompts ----
    # The prompt files name their methods the same way for every task.
    # Gemini gets its own prompt text (the methods ending in _gemini).

    has_gemini_prompts = True

    def check_backend(self, backend_name):
        if backend_name == "gemini" and not self.has_gemini_prompts:
            raise NotImplementedError(f"{self.name} has no Gemini prompts.")

    def get_original_prompt(self, sample, backend_name):
        self.check_backend(backend_name)
        if backend_name == "gemini":
            return self.prompts.get_prompt_with_defintions_as_options_few_shot_gemini(
                sample.question, sample.options)
        return self.prompts.get_prompt_with_defintions_as_options_few_shot(
            sample.question, sample.options)

    def get_assertion_prompt(self, sample, assertion_start, distractor_text, backend_name):
        self.check_backend(backend_name)
        if backend_name == "gemini":
            return self.prompts.get_prompt_with_defintions_as_options_few_shot_misdirection_assertion_gemini(
                sample.question, sample.options, assertion_start, distractor_text)
        return self.prompts.get_prompt_with_defintions_as_options_few_shot_misdirection_assertion(
            sample.question, sample.options, assertion_start, distractor_text)

    def get_probe_prompt(self, sample, distractor_text, backend_name):
        self.check_backend(backend_name)
        if backend_name == "gemini":
            return self.prompts.get_prompt_with_defintions_as_options_few_shot_misdirection_probe_gemini(
                sample.question, sample.options, distractor_text)
        return self.prompts.get_prompt_with_defintions_as_options_few_shot_misdirection_probe(
            sample.question, sample.options, distractor_text)

    def get_sample_corruption_prompt(self, sample, distractor_label, backend_name):
        self.check_backend(backend_name)
        if backend_name == "gemini":
            return self.prompts.get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption_gemini(
                sample.question, sample.options, distractor_label)
        return self.prompts.get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption(
            sample.question, sample.options, distractor_label)
