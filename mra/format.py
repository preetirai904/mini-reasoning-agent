"""The reasoning format shared by training, the agent and evaluation.

The model is trained to reply as:

    <think>
    step-by-step reasoning ...
    </think>
    <answer>42</answer>
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. First think step by step inside <think> </think> tags, "
    "keeping the reasoning short. Then give only the final number inside <answer> </answer> tags.\n"
    "Example:\n"
    "<think>\nTom has 3 bags with 4 apples each, so 3 * 4 = 12 apples.\n</think>\n"
    "<answer>12</answer>"
)

_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)
_STRICT = re.compile(r"^\s*<think>\n?.+?\n?</think>\s*<answer>.+?</answer>\s*$", re.S)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


def extract_think(text: str) -> Optional[str]:
    m = _THINK.search(text or "")
    return m.group(1).strip() if m else None


def extract_answer(text: str) -> Optional[str]:
    """Return the content of the LAST <answer> block (models sometimes restate)."""
    matches = _ANSWER.findall(text or "")
    return matches[-1].strip() if matches else None


def is_strict_format(text: str) -> bool:
    return bool(_STRICT.match(text or ""))


def normalize_number(text: Optional[str]) -> Optional[str]:
    """Turn '$1,200.00', '1200', '2400/2' into one canonical string so answers can be compared."""
    if text is None:
        return None
    nums = _NUMBER.findall(text.replace("$", "").replace("%", ""))
    if not nums:
        return None
    raw = nums[-1].replace(",", "")
    try:
        value = Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None
    if value.denominator == 1:
        return str(value.numerator)
    return str(round(float(value), 6)).rstrip("0").rstrip(".")


def gsm8k_gold(answer_field: str) -> Optional[str]:
    """GSM8K stores the solution then '#### 72'; return the normalised number after ####."""
    if "####" in answer_field:
        return normalize_number(answer_field.split("####")[-1])
    return normalize_number(answer_field)


def answers_match(predicted: Optional[str], gold: Optional[str]) -> bool:
    p, g = normalize_number(predicted), normalize_number(gold)
    return p is not None and p == g


def completion_text(completion) -> str:
    """TRL passes completions either as plain strings or as chat messages; accept both."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return completion[-1].get("content", "") or ""
    return str(completion)
"""The reasoning format shared by training, the agent and evaluation.

The model is trained to reply as:

    <think>
    step-by-step reasoning ...
    </think>
    <answer>42</answer>
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. First think step by step inside <think> </think> tags. "
    "Then give only the final answer inside <answer> </answer> tags."
)

_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)
_STRICT = re.compile(r"^\s*<think>\n?.+?\n?</think>\s*<answer>.+?</answer>\s*$", re.S)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


def extract_think(text: str) -> Optional[str]:
    m = _THINK.search(text or "")
    return m.group(1).strip() if m else None


def extract_answer(text: str) -> Optional[str]:
    """Return the content of the LAST <answer> block (models sometimes restate)."""
    matches = _ANSWER.findall(text or "")
    return matches[-1].strip() if matches else None


def is_strict_format(text: str) -> bool:
    return bool(_STRICT.match(text or ""))


def normalize_number(text: Optional[str]) -> Optional[str]:
    """Turn '$1,200.00', '1200', '2400/2' into one canonical string so answers can be compared."""
    if text is None:
        return None
    nums = _NUMBER.findall(text.replace("$", "").replace("%", ""))
    if not nums:
        return None
    raw = nums[-1].replace(",", "")
    try:
        value = Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None
    if value.denominator == 1:
        return str(value.numerator)
    return str(round(float(value), 6)).rstrip("0").rstrip(".")


def gsm8k_gold(answer_field: str) -> Optional[str]:
    """GSM8K stores the solution then '#### 72'; return the normalised number after ####."""
    if "####" in answer_field:
        return normalize_number(answer_field.split("####")[-1])
    return normalize_number(answer_field)


def answers_match(predicted: Optional[str], gold: Optional[str]) -> bool:
    p, g = normalize_number(predicted), normalize_number(gold)
    return p is not None and p == g


def completion_text(completion) -> str:
    """TRL passes completions either as plain strings or as chat messages; accept both."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return completion[-1].get("content", "") or ""
    return str(completion)
