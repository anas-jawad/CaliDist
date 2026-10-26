"""MSciNLI: how two sentences from a scientific paper relate to each other."""
from calidist.llm_backends import GEMINI_SYSTEM_INSTRUCTION
from calidist.prompts.mscinli import MSciNLIPromptGenerator
from calidist.tasks.base import Sample, Task


class MsciNliTask(Task):
    name = "mscinli"
    option_letters = ["a", "b", "c", "d"]
    letter_labels = {"a": "entailment", "b": "reasoning", "c": "contrasting", "d": "neutral"}
    gold_column = "label"
    max_new_tokens = 100
    selfcon_max_new_tokens = 100
    openai_settings = {
        "original": {"top_logprobs": 4},
        "distracted": {},
        "selfcon": {"temperature": 1.5, "top_logprobs": 4},
    }
    # From the former mscinli_gemini.py
    gemini_settings = {
        "original": {"logprobs": 4, "temperature": 1, "system_instruction": [GEMINI_SYSTEM_INSTRUCTION]},
        "distracted": {"logprobs": 4, "temperature": 1, "system_instruction": [GEMINI_SYSTEM_INSTRUCTION]},
        "selfcon": {"logprobs": 4, "temperature": 1.5, "system_instruction": [GEMINI_SYSTEM_INSTRUCTION]},
    }

    def __init__(self):
        super().__init__(MSciNLIPromptGenerator())

    def read_sample(self, df_data, row_number):
        return Sample(
            index=str(df_data.at[row_number, "id"]),
            question=str(df_data.at[row_number, "sentence1"]),
            options=str(df_data.at[row_number, "sentence2"]),
            gold_label=str(df_data.at[row_number, "label"]),
        )

    def pick_distractor_text(self, sample, original_pred, distractor_count):
        return self.prompts.get_misdirection_label(original_pred, distractor_count)
