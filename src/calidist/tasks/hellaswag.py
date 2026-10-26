"""HellaSwag: pick the most likely ending of a short scene from four options."""
from calidist.prompts.hellaswag import HellaswagPromptGenerator
from calidist.tasks.base import Sample, Task


class HellaswagTask(Task):
    name = "hellaswag"
    option_letters = ["a", "b", "c", "d"]
    # Labels are the option positions 0 to 3
    letter_labels = {"a": 0, "b": 1, "c": 2, "d": 3}
    gold_column = "label"
    max_new_tokens = 150
    selfcon_max_new_tokens = 150
    openai_settings = {
        "original": {"top_logprobs": 4},
        "distracted": {},
        "selfcon": {"temperature": 1.5, "top_logprobs": 4},
    }
    gemini_settings = {
        "original": {"logprobs": 4, "temperature": 0},
        "distracted": {"temperature": 0},
        "selfcon": {"logprobs": 5, "temperature": 0.5},
    }

    def __init__(self):
        super().__init__(HellaswagPromptGenerator())

    def read_sample(self, df_data, row_number):
        return Sample(
            index=df_data.at[row_number, "ind"],
            question=str(df_data.at[row_number, "ctx"]),
            options=df_data.at[row_number, "endings"],
            gold_label=str(df_data.at[row_number, "label"]),
        )

    def pick_distractor_text(self, sample, original_pred, distractor_count):
        return self.prompts.get_misdirection_label(sample.options, original_pred, distractor_count)
