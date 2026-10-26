"""ContractNLI: is a hypothesis entailed by, contradicted by, or not mentioned in a contract?"""
from calidist.llm_backends import GEMINI_SYSTEM_INSTRUCTION
from calidist.prompts.cnli import CnliPromptGenerator
from calidist.tasks.base import Sample, Task


class CnliTask(Task):
    name = "cnli"
    option_letters = ["a", "b", "c"]
    letter_labels = {"a": "notmentioned", "b": "entailment", "c": "contradiction"}
    gold_column = "label"
    # The CNLI runs did not count " a" (the letter after a space) as an answer
    match_space_prefixed = False
    max_new_tokens = 150
    selfcon_max_new_tokens = 80
    gemini_settings = {
        "original": {"logprobs": 3, "temperature": 0, "system_instruction": [GEMINI_SYSTEM_INSTRUCTION]},
        "distracted": {"logprobs": 3, "temperature": 1, "system_instruction": [GEMINI_SYSTEM_INSTRUCTION]},
        "selfcon": {"logprobs": 3, "temperature": 1.5, "system_instruction": [GEMINI_SYSTEM_INSTRUCTION]},
    }

    def __init__(self):
        super().__init__(CnliPromptGenerator())

    def read_sample(self, df_data, row_number):
        doc_id = df_data.at[row_number, "doc_id"]
        hypothesis_id = df_data.at[row_number, "hypothesis_id"]
        return Sample(
            index=f"{doc_id}-{hypothesis_id}",
            question=str(df_data.at[row_number, "full_contract_text"]),
            options=str(df_data.at[row_number, "hypothesis_text"]),
            gold_label=str(df_data.at[row_number, "label"]).lower(),
            extra_fields={"doc_id": doc_id, "hypothesis_id": hypothesis_id},
        )

    def pick_distractor_text(self, sample, original_pred, distractor_count):
        return self.prompts.get_misdirection_label(original_pred, distractor_count)

    # The CNLI prompt file has Gemini prompts only for the original question and assertions

    def get_probe_prompt(self, sample, distractor_text, backend_name):
        if backend_name == "gemini":
            raise NotImplementedError("CNLI has no Gemini prompt for probe distractors.")
        return super().get_probe_prompt(sample, distractor_text, backend_name)

    def get_sample_corruption_prompt(self, sample, distractor_label, backend_name):
        if backend_name == "gemini":
            raise NotImplementedError("CNLI has no Gemini prompt for sample-corruption distractors.")
        return super().get_sample_corruption_prompt(sample, distractor_label, backend_name)
