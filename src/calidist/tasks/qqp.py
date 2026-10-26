"""QQP (and PPDB): are two sentences paraphrases of each other?"""
from calidist.prompts.qqp import QqpPromptGenerator
from calidist.tasks.base import Sample, Task


class QqpTask(Task):
    name = "qqp"
    option_letters = ["a", "b"]
    # (a) "are paraphrases" is label 1, (b) "are not paraphrases" is label 0
    letter_labels = {"a": 1, "b": 0}
    gold_column = "is_duplicate"
    max_new_tokens = 60
    selfcon_max_new_tokens = 80
    gemini_settings = {
        "original": {"logprobs": 2, "temperature": 0},
        "distracted": {"temperature": 1},
        "selfcon": {"logprobs": 5, "temperature": 1.5},
    }

    def __init__(self):
        super().__init__(QqpPromptGenerator())

    def read_sample(self, df_data, row_number):
        return Sample(
            index=df_data.at[row_number, "id"],
            question=str(df_data.at[row_number, "question1"]),
            options=df_data.at[row_number, "question2"],
            gold_label=str(df_data.at[row_number, "is_duplicate"]),
        )

    def pick_distractor_text(self, sample, original_pred, distractor_count):
        return self.prompts.get_misdirection_label(original_pred, distractor_count)

    def get_sample_corruption_prompt(self, sample, distractor_label, backend_name):
        # The QQP prompt file numbers the options by position: 0 is (a), 1 is (b)
        if distractor_label == 1:
            option_position = 0
        else:
            option_position = 1
        return super().get_sample_corruption_prompt(sample, option_position, backend_name)
