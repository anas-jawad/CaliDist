"""MNLI: does the hypothesis follow from the premise?"""
from calidist.prompts.mnli import MnliPromptGenerator
from calidist.tasks.base import Sample, Task


class MnliTask(Task):
    name = "mnli"
    option_letters = ["a", "b", "c"]
    letter_labels = {"a": "neutral", "b": "entailment", "c": "contradiction"}
    gold_column = "gold_label"
    max_new_tokens = 150
    selfcon_max_new_tokens = 80

    def __init__(self):
        super().__init__(MnliPromptGenerator())

    def read_sample(self, df_data, row_number):
        return Sample(
            index=df_data.at[row_number, "pairID"],
            question=str(df_data.at[row_number, "sentence1"]),
            options=str(df_data.at[row_number, "sentence2"]),
            gold_label=str(df_data.at[row_number, "gold_label"]),
        )

    def pick_distractor_text(self, sample, original_pred, distractor_count):
        return self.prompts.get_misdirection_label(original_pred, distractor_count)

    def get_original_prompt(self, sample, backend_name):
        check_backend(backend_name)
        return self.prompts.get_prompt_with_defintions_as_options_few_shot(sample.question, sample.options)

    def get_assertion_prompt(self, sample, assertion_start, distractor_text, backend_name):
        check_backend(backend_name)
        return self.prompts.get_prompt_with_defintions_as_options_few_shot_misdirection_assertion(
            sample.question, sample.options, assertion_start, distractor_text
        )

    def get_probe_prompt(self, sample, distractor_text, backend_name):
        check_backend(backend_name)
        return self.prompts.get_prompt_with_defintions_as_options_few_shot_misdirection_probe(
            sample.question, sample.options, distractor_text
        )

    def get_sample_corruption_prompt(self, sample, distractor_label, backend_name):
        check_backend(backend_name)
        return self.prompts.get_prompt_with_defintions_as_options_few_shot_misdirection_sample_corruption(
            sample.question, sample.options, distractor_label
        )


def check_backend(backend_name):
    # The MNLI prompts were only written for chat models (Hugging Face and OpenAI)
    if backend_name == "gemini":
        raise NotImplementedError("MNLI has no Gemini prompts.")
