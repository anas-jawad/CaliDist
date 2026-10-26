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
    # The MNLI prompts were only written for chat models (Hugging Face and OpenAI)
    has_gemini_prompts = False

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
