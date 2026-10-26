"""Yahoo Answers: pick the topic of a question from ten options."""
from calidist.prompts.yahoo import YahooPromptGenerator
from calidist.tasks.base import Sample, Task


class YahooTask(Task):
    name = "yahoo"
    option_letters = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    # Labels are the topic numbers 1 to 10
    letter_labels = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "h": 8, "i": 9, "j": 10}
    gold_column = "gold_label"
    # Only lowercase letters count as an answer: uppercase "I" is the word "I"
    match_both_cases = False
    max_new_tokens = 80
    selfcon_max_new_tokens = 80
    # The Yahoo Answers prompts were only written for chat models
    has_gemini_prompts = False

    def __init__(self):
        super().__init__(YahooPromptGenerator())

    def read_sample(self, df_data, row_number):
        return Sample(
            index=row_number + 1,
            question=str(df_data.at[row_number, "question"]),
            options=str(df_data.at[row_number, "context"]),
            gold_label=str(df_data.at[row_number, "gold_label"]),
        )

    def pick_distractor_text(self, sample, original_pred, distractor_count):
        return self.prompts.get_misdirection_label(original_pred, distractor_count)
