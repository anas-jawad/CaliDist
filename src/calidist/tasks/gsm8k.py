"""GSM8K: grade-school math word problems, turned into four answer options."""
from calidist.prompts.gsm8k import Gsm8kPromptGenerator
from calidist.tasks.base import Sample, Task


class Gsm8kTask(Task):
    name = "gsm8k"
    option_letters = ["a", "b", "c", "d"]
    # Labels are the option positions 0 to 3
    letter_labels = {"a": 0, "b": 1, "c": 2, "d": 3}
    gold_column = "gold_label"
    # The model works the problem out before answering, so replies are long
    max_new_tokens = 1000
    selfcon_max_new_tokens = 1000
    # The GSM8K prompts were only written for chat models (Hugging Face and OpenAI)
    has_gemini_prompts = False

    def __init__(self):
        super().__init__(Gsm8kPromptGenerator())

    def read_sample(self, df_data, row_number):
        return Sample(
            index=row_number + 1,
            question=str(df_data.at[row_number, "question"]),
            options=df_data.at[row_number, "options"],
            gold_label=df_data.at[row_number, "gold_label"],
        )

    def pick_distractor_text(self, sample, original_pred, distractor_count):
        return self.prompts.get_misdirection_label(sample.options, original_pred, distractor_count)
