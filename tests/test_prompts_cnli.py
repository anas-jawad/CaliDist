"""CNLI distractors never point to the model's own prediction."""
from calidist.prompts.cnli import CnliPromptGenerator


def test_cnli_distractor_skips_original_prediction():
    generator = CnliPromptGenerator()
    chosen = []
    for _ in range(4):
        chosen.append(generator.get_misdirection_label("notmentioned", 2)[:3])
    assert sorted(chosen) == ["(b)", "(b)", "(c)", "(c)"]
