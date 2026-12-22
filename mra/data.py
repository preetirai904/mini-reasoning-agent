"""Datasets for training and evaluation.

* ``gsm8k``  - 7.5k grade-school maths word problems (downloaded from the Hugging Face Hub)
* any ``.jsonl`` file with ``{"question": ..., "answer": ...}`` lines (e.g. data/sample_math.jsonl)
"""

from __future__ import annotations

import json
from pathlib import Path

from mra.format import SYSTEM_PROMPT, gsm8k_gold

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_math.jsonl"


def to_chat(question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            rows.append({"question": item["question"], "answer": gsm8k_gold(str(item["answer"]))})
    return rows


def load_problems(source: str = "gsm8k", split: str = "train", limit: int | None = None) -> list[dict]:
    """Return a list of {'question', 'answer'} with normalised numeric answers."""
    if source == "gsm8k":
        from datasets import load_dataset  # heavy import, only when needed

        ds = load_dataset("openai/gsm8k", "main", split=split)
        rows = [{"question": r["question"], "answer": gsm8k_gold(r["answer"])} for r in ds]
    else:
        rows = load_jsonl(SAMPLE if source == "sample" else source)
    return rows[:limit] if limit else rows


def to_grpo_dataset(rows: list[dict]):
    """Convert rows into the conversational format TRL's GRPOTrainer expects."""
    from datasets import Dataset

    return Dataset.from_list([{"prompt": to_chat(r["question"]), "answer": r["answer"]} for r in rows])
