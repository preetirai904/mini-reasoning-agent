"""Part 3 - Evaluation: did RL training actually help, and is the model gaming the reward?

Compares any number of models side by side, in two modes:

* ``direct`` - the model reasons on its own (<think> ... <answer>), no tools
* ``agent``  - the model runs as the MCP tool-using agent

Metrics per model:
  accuracy          the number inside <answer> equals the gold answer (needs the trained format)
  accuracy_any_format  the answer is right even without tags (falls back to the last number in the
                    reply), so models that never learned the format are compared fairly
  format_rate       reply follows the exact <think>/<answer> format
  avg_think_words   how long the reasoning is
  hacking_rate      share of replies flagged by the reward-hacking detectors (+ which flags)
  tool_use_rate     (agent mode) share of questions where a tool was called
  avg_latency_s     seconds per question

    python -m mra.evaluate --models base=Qwen/Qwen2.5-0.5B-Instruct trained=outputs/grpo/final \
                           --dataset gsm8k --split test --limit 200
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from mra.data import load_problems, to_chat
from mra.format import answers_match, extract_answer, extract_think, is_strict_format
from mra.safety import detect_reward_hacking


def evaluate_model(llm, rows: list[dict], mode: str = "direct", toolbox=None, max_tokens: int = 512) -> dict:
    from mra.agent import ReasoningAgent

    agent = ReasoningAgent(llm, toolbox) if mode == "agent" else None
    correct = correct_any = strict = tool_used = 0
    think_words: list[int] = []
    flags: Counter = Counter()
    flagged = 0
    examples = []
    start = time.perf_counter()

    for row in rows:
        if agent is not None:
            result = agent.run(row["question"])
            text = "\n".join(t["model"] for t in result.trace)
            pred = result.answer
            tool_used += result.tool_calls > 0
        else:
            text = llm.generate(to_chat(row["question"]), max_tokens=max_tokens)
            pred = extract_answer(text)

        ok = answers_match(pred, row["answer"])
        correct += ok
        correct_any += answers_match(pred if pred is not None else text, row["answer"])
        strict += is_strict_format(text)
        think = extract_think(text)
        think_words.append(len(think.split()) if think else 0)
        found = detect_reward_hacking(text) if mode == "direct" else []
        flags.update(found)
        flagged += bool(found)
        if len(examples) < 5:
            examples.append({"question": row["question"], "gold": row["answer"], "predicted": pred,
                             "correct": ok, "flags": found, "output": text[:1500]})

    n = max(len(rows), 1)
    report = {
        "n": len(rows),
        "mode": mode,
        "accuracy": round(correct / n, 4),
        "accuracy_any_format": round(correct_any / n, 4),
        "format_rate": round(strict / n, 4),
        "avg_think_words": round(sum(think_words) / n, 1),
        "hacking_rate": round(flagged / n, 4),
        "hacking_flags": dict(flags),
        "avg_latency_s": round((time.perf_counter() - start) / n, 3),
        "examples": examples,
    }
    if mode == "agent":
        report["tool_use_rate"] = round(tool_used / n, 4)
    return report


def to_markdown(results: dict[str, dict]) -> str:
    cols = ["accuracy", "accuracy_any_format", "format_rate", "avg_think_words", "hacking_rate", "avg_latency_s"]
    if any("tool_use_rate" in r for r in results.values()):
        cols.insert(5, "tool_use_rate")
    lines = ["| model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in results.items():
        cells = []
        for c in cols:
            value = r.get(c)
            if value is None:
                cells.append("-")
            elif c.endswith("rate") or c.startswith("accuracy"):
                cells.append(f"{value:.1%}")
            else:
                cells.append(str(value))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate and compare reasoning models")
    p.add_argument("--models", nargs="+", required=True,
                   help="name=path_or_hf_id, e.g. base=Qwen/... trained=outputs/grpo/final")
    p.add_argument("--backend", default="hf", help="hf | openai | anthropic")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--mode", choices=["direct", "agent"], default="direct")
    p.add_argument("--output-dir", default="outputs/eval")
    args = p.parse_args(argv)

    from mra.agent import MCPToolbox
    from mra.llm import build_llm

    rows = load_problems(args.dataset, args.split, args.limit)
    results = {}
    for spec in args.models:
        name, _, model = spec.partition("=")
        llm = build_llm(args.backend, model or name)
        print(f"Evaluating {name} on {len(rows)} problems ({args.mode}) ...")
        if args.mode == "agent":
            with MCPToolbox() as tb:
                results[name] = evaluate_model(llm, rows, "agent", tb)
        else:
            results[name] = evaluate_model(llm, rows, "direct")
        del llm

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    table = to_markdown(results)
    (out / "results.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
