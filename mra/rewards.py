"""Verifiable reward functions for RLVR / GRPO training.

Each function follows the TRL ``GRPOTrainer`` signature::

    reward_fn(prompts, completions, **dataset_columns) -> list[float]

The rewards are deliberately simple and *verifiable*: the final answer is checked
against the gold number, so no learned reward model (and no human labels) is needed.
Anti-reward-hacking terms are built in, see ``mra.safety`` for the detectors.
"""

from __future__ import annotations

from mra.format import (
    answers_match,
    completion_text,
    extract_answer,
    extract_think,
    is_strict_format,
)
from mra.safety import detect_reward_hacking


def correctness_reward(prompts, completions, answer, **kwargs) -> list[float]:
    """+2.0 if the number in <answer> equals the gold answer.

    +1.0 if there is no <answer> tag but the last number in the reply is right. Small models
    rarely use the tags at first; without this partial credit every reward is 0, all answers in a
    GRPO group tie, and there is no learning signal. Tagged answers still earn far more.
    """
    out = []
    for completion, gold in zip(completions, answer):
        text = completion_text(completion)
        pred = extract_answer(text)
        if pred is not None:
            out.append(2.0 if answers_match(pred, gold) else 0.0)
        else:
            out.append(1.0 if answers_match(text, gold) else 0.0)
    return out


def format_reward(prompts, completions, **kwargs) -> list[float]:
    """+0.5 for the exact <think>…</think><answer>…</answer> layout, +0.25 if both tags merely appear."""
    out = []
    for completion in completions:
        text = completion_text(completion)
        if is_strict_format(text):
            out.append(0.5)
        elif extract_think(text) is not None and extract_answer(text) is not None:
            out.append(0.25)
        else:
            out.append(0.0)
    return out


def integer_answer_reward(prompts, completions, **kwargs) -> list[float]:
    """+0.25 when the answer is a bare number (GSM8K answers always are). Speeds up early learning."""
    out = []
    for completion in completions:
        pred = extract_answer(completion_text(completion)) or ""
        cleaned = pred.replace(",", "").replace("$", "").strip()
        out.append(0.25 if cleaned.lstrip("-").replace(".", "", 1).isdigit() else 0.0)
    return out


def anti_hacking_penalty(prompts, completions, **kwargs) -> list[float]:
    """Negative reward for known reward-hacking patterns (empty reasoning, several answers, tag spam...)."""
    return [-0.5 * len(detect_reward_hacking(completion_text(c))) for c in completions]


ALL_REWARDS = [correctness_reward, format_reward, integer_answer_reward, anti_hacking_penalty]
"""Verifiable reward functions for RLVR / GRPO training.

Each function follows the TRL ``GRPOTrainer`` signature::

    reward_fn(prompts, completions, **dataset_columns) -> list[float]

The rewards are deliberately simple and *verifiable*: the final answer is checked
against the gold number, so no learned reward model (and no human labels) is needed.
Anti-reward-hacking terms are built in, see ``mra.safety`` for the detectors.
"""

from __future__ import annotations

from mra.format import (
    answers_match,
    completion_text,
    extract_answer,
    extract_think,
    is_strict_format,
)
from mra.safety import detect_reward_hacking


def correctness_reward(prompts, completions, answer, **kwargs) -> list[float]:
    """+2.0 if the number in <answer> equals the gold answer, else 0."""
    out = []
    for completion, gold in zip(completions, answer):
        pred = extract_answer(completion_text(completion))
        out.append(2.0 if answers_match(pred, gold) else 0.0)
    return out


def format_reward(prompts, completions, **kwargs) -> list[float]:
    """+0.5 for the exact <think>…</think><answer>…</answer> layout, +0.25 if both tags merely appear."""
    out = []
    for completion in completions:
        text = completion_text(completion)
        if is_strict_format(text):
            out.append(0.5)
        elif extract_think(text) is not None and extract_answer(text) is not None:
            out.append(0.25)
        else:
            out.append(0.0)
    return out


def integer_answer_reward(prompts, completions, **kwargs) -> list[float]:
    """+0.25 when the answer is a bare number (GSM8K answers always are). Speeds up early learning."""
    out = []
    for completion in completions:
        pred = extract_answer(completion_text(completion)) or ""
        cleaned = pred.replace(",", "").replace("$", "").strip()
        out.append(0.25 if cleaned.lstrip("-").replace(".", "", 1).isdigit() else 0.0)
    return out


def anti_hacking_penalty(prompts, completions, **kwargs) -> list[float]:
    """Negative reward for known reward-hacking patterns (empty reasoning, several answers, tag spam...)."""
    return [-0.5 * len(detect_reward_hacking(completion_text(c))) for c in completions]


ALL_REWARDS = [correctness_reward, format_reward, integer_answer_reward, anti_hacking_penalty]
