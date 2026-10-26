"""Reading the stated confidence out of a model's reply."""
import re


def check_regex(text):
    """The first 2- or 3-digit number followed by "%" in the text, or 0."""
    confidence = 0
    match = re.search(r"\d{2,3}(?=%)", text)
    if match:
        confidence = int(match.group())
    return confidence


def get_verbal_confidence(text):
    """The confidence the model stated, from 0 to 1 (0 when it stated none)."""
    if text is None:
        return 0.0
    return float(check_regex(text)) / 100
