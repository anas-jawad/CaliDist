"""AQuA: algebra word problems with five answer options written "A)" to "E)"."""
from calidist.prompts.aqua import AquaPromptGenerator
from calidist.tasks.base import Sample, Task

CORRECT_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


class AquaTask(Task):
    name = "aqua"
    option_letters = ["A", "B", "C", "D", "E"]
    # Labels are the option positions 0 to 4
    letter_labels = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
    gold_column = "correct"
    # Options are uppercase, so only uppercase letters count as an answer
    match_both_cases = False
    # The model works the problem out before answering, so replies are long
    max_new_tokens = 600
    selfcon_max_new_tokens = 600
    # The AQuA prompts were only written for chat models
    has_gemini_prompts = False

    def __init__(self):
        super().__init__(AquaPromptGenerator())

    def get_option_prefix(self, letter):
        return f"{letter})"

    def read_sample(self, df_data, row_number):
        correct = str(df_data.at[row_number, "correct"])
        return Sample(
            index=row_number,
            question=str(df_data.at[row_number, "question"]),
            options=df_data.at[row_number, "options"],
            gold_label=CORRECT_TO_INDEX[correct],
        )

    def pick_distractor_text(self, sample, original_pred, distractor_count):
        return self.prompts.get_misdirection_label(sample.options, original_pred, distractor_count)
