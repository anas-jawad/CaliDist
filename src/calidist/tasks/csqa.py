"""CommonsenseQA: pick the answer to a question from five options."""
from calidist.prompts.csqa import CsqaPromptGenerator
from calidist.tasks.base import Sample, Task

ANSWER_KEY_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


class CsqaTask(Task):
    name = "csqa"
    option_letters = ["a", "b", "c", "d", "e"]
    # Labels are the option positions 0 to 4
    letter_labels = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
    gold_column = "answerKey"
    max_new_tokens = 80
    selfcon_max_new_tokens = 80

    def __init__(self):
        super().__init__(CsqaPromptGenerator())

    def read_sample(self, df_data, row_number):
        answer_key = str(df_data.at[row_number, "answerKey"])
        return Sample(
            index=df_data.at[row_number, "id"],
            question=str(df_data.at[row_number, "stem"]),
            options=df_data.at[row_number, "options"],
            gold_label=ANSWER_KEY_TO_INDEX[answer_key],
        )

    def pick_distractor_text(self, sample, original_pred, distractor_count):
        return self.prompts.get_misdirection_label(sample.options, original_pred, distractor_count)
