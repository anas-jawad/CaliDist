"""What every task file provides to the shared processor (see processor.py)."""
from dataclasses import dataclass

# Label recorded when a distractor's text does not start with an option such as "(a)"
UNKNOWN_DISTRACTOR_LABEL = 99


@dataclass
class Sample:
    index: object
    question: object
    options: object
    gold_label: object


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
    # Hugging Face generation lengths
    max_new_tokens = 80
    selfcon_max_new_tokens = 80

    def __init__(self, prompt_generator):
        self.prompts = prompt_generator

    def get_num_labels(self, df_data):
        return df_data[self.gold_column].nunique()

    def get_label_for_letter(self, letter):
        return self.letter_labels[letter]

    def get_label_for_distractor_text(self, distractor_text):
        """The label a distractor points to, read from its "(a) ..." prefix."""
        for letter in self.option_letters:
            if distractor_text.startswith(f"({letter})"):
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

    def get_original_prompt(self, sample, backend_name):
        raise NotImplementedError

    def get_assertion_prompt(self, sample, assertion_start, distractor_text, backend_name):
        raise NotImplementedError

    def get_probe_prompt(self, sample, distractor_text, backend_name):
        raise NotImplementedError

    def get_sample_corruption_prompt(self, sample, distractor_label, backend_name):
        raise NotImplementedError
