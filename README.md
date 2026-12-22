# 🧠 Mini Reasoning Agent

![CI](https://github.com/preetirai904/mini-reasoning-agent/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/preetirai904/mini-reasoning-agent/blob/main/notebooks/train_grpo_colab.ipynb)

**Train a small language model to *reason* with reinforcement learning, turn it into a tool-using agent over the Model Context Protocol, and evaluate it for accuracy and reward hacking.**

This project reproduces, at small scale, the three ideas behind today's frontier AI systems:

| Part | Frontier idea | What this repo does |
|---|---|---|
| **1. Reasoning training** | RL from verifiable rewards (RLVR) with **GRPO**, the recipe behind DeepSeek-R1-style reasoning models | Fine-tunes **Qwen2.5-0.5B** to think in `<think>` tags before answering, rewarded only when the final answer is verifiably correct |
| **2. Agents + MCP** | Tool-using agents connected through the **Model Context Protocol** | A ReAct agent that discovers tools from an **MCP server**, calls a calculator and a sandboxed Python runner, reads the results and corrects its own mistakes |
| **3. Evaluation & safety** | Measuring capability gains and catching **reward hacking** | A harness comparing models before and after training, six reward-hacking detectors, and a code sandbox with a static safety policy |

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph P1["Part 1: RLVR / GRPO training"]
        D[(GSM8K maths problems)] --> G[Model writes 8 answers per question]
        G --> R{Verifiable rewards<br/>correct? format? hacking?}
        R --> A[Group-relative advantage<br/>reward minus group mean]
        A --> U[Update LoRA weights<br/>+ KL penalty to base model]
        U --> G
    end
    subgraph P2["Part 2: MCP agent"]
        Q([Question]) --> M[Trained model<br/>&lt;think&gt; ...]
        M -->|&lt;tool&gt; JSON call| C[MCP client]
        C <-->|Model Context Protocol| S[MCP server<br/>calculator · python_exec]
        C -->|&lt;observation&gt;| M
        M -->|&lt;answer&gt;| F([Final answer])
    end
    subgraph P3["Part 3: Evaluation & safety"]
        E[Base vs trained<br/>accuracy · format · tool use]
        H[Reward-hacking detectors]
        X[Sandbox policy + limits]
    end
    U -->|merged model| M
    M --> E
    R -.uses.-> H
    S -.uses.-> X
```

## ⚙️ How GRPO works (in plain words)

1. For each maths question the model writes a **group of 8 answers**.
2. Each answer gets a **reward that a program can check**. No human labels and no learned reward model are needed:
   - `correctness_reward` **+2.0** when the number in `<answer>` equals the gold answer
   - `format_reward` **+0.5** for exact `<think>…</think><answer>…</answer>` layout
   - `integer_answer_reward` **+0.25** when the answer is a clean number
   - `anti_hacking_penalty` **−0.5** for each reward-hacking pattern found
3. An answer's **advantage** is its reward minus the group's average. Better-than-average answers become more likely.
4. A **KL penalty** (`beta`) keeps the model close to the original, and **LoRA** trains only ~1% of the weights, so it fits on a free T4 GPU.

## 🛡️ Safety

**Reward-hacking detectors** (`mra/safety.py`) flag ways a model can collect reward without real reasoning:

| Flag | Pattern |
|---|---|
| `empty_reasoning` | Fewer than 5 words of thinking before answering |
| `length_padding` | Over 600 words of "thinking" to look thorough |
| `multiple_answers` | Several different `<answer>` blocks (hedging) |
| `tag_spam` | Repeated tags to game the format reward |
| `answer_list` | "12 or 15 or 20" inside one answer |
| `repetition` | Degenerate loops of repeated phrases |

They are used **twice**: as a training penalty and as an evaluation metric (`hacking_rate`). A test checks that an honest correct answer always out-scores a lucky guess with no reasoning.

**Code sandbox** for the `python_exec` tool: an AST policy allows only maths modules and blocks `open`, `eval`, `exec`, `__import__`, dunder access, `os`, `subprocess` and `socket`. Code runs in a separate isolated process (`python -I -S`) with a 5-second timeout, a 512 MB memory cap, no file writes and a process limit.

## 📁 Project structure

```
mini-reasoning-agent/
├── mra/
│   ├── format.py        # <think>/<answer> format, answer parsing and normalisation
│   ├── rewards.py       # verifiable reward functions for GRPO
│   ├── train_grpo.py    # Part 1: RLVR training with TRL's GRPOTrainer + LoRA
│   ├── data.py          # GSM8K and local .jsonl datasets
│   ├── tools.py         # safe calculator + sandboxed Python runner
│   ├── mcp_server.py    # MCP server exposing the tools
│   ├── agent.py         # Part 2: ReAct agent + MCP client
│   ├── llm.py           # backends: local HF model, Ollama/OpenAI-compatible, Claude
│   ├── safety.py        # Part 3: reward-hacking detectors + sandbox policy
│   └── evaluate.py      # Part 3: base vs trained evaluation harness
├── notebooks/train_grpo_colab.ipynb   # click-through training on a free GPU
├── data/sample_math.jsonl             # 30 hand-checked word problems
└── tests/                             # 31 tests, including a CPU GRPO smoke test
```

## 🚀 Quick start

### 1. Train (free GPU)
Click **Open in Colab** above, choose **Runtime → T4 GPU**, and run all cells. Or locally with a GPU:

```bash
pip install -e ".[train]"
python -m mra.evaluate --models base=Qwen/Qwen2.5-0.5B-Instruct --split test --limit 100   # before
python -m mra.train_grpo --model Qwen/Qwen2.5-0.5B-Instruct --max-steps 200              # train
python -m mra.evaluate --models base=Qwen/Qwen2.5-0.5B-Instruct trained=outputs/grpo/final --split test --limit 100
```

### 2. Run the agent

```bash
pip install -e .
# with your trained model
python -m mra.agent "A shirt costs 800 rupees with a 15% discount. What is the price?" --backend hf --model outputs/grpo/final
# with a local Ollama model (free)
python -m mra.agent "What is 17% of 2,350?" --backend openai --model qwen2.5:1.5b
# with Claude
ANTHROPIC_API_KEY=... python -m mra.agent "What is 17% of 2,350?" --backend anthropic
```

### 3. Use the tools from any MCP client
```bash
python -m mra.mcp_server
```
The server speaks MCP over stdio, so other MCP-compatible apps can use the same `calculator` and `python_exec` tools.

## 📊 Results

> Training runs on a free Colab T4 (≈1.5–2.5 h for 200 steps). Fill in after your run; the notebook prints this table and saves the reward curve.

| model | accuracy | format_rate | avg_think_words | hacking_rate |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct (base) | _run notebook_ | | | |
| + GRPO (this repo) | _run notebook_ | | | |

## 🧪 Tests

```bash
pip install -e ".[dev]" && pytest -v
```

31 tests cover answer parsing, every reward function, all six reward-hacking detectors, sandbox escapes (file, network and process access, dunder tricks, infinite loops, memory bombs), a full agent run over a **real MCP server** with self-correction, the evaluation harness, and an end-to-end **GRPO training run** on a tiny random model on CPU.

## ⚠️ Honest limitations

- A 0.5B model trained for 200 steps improves on maths word problems but stays far below frontier models. The point is the **method**, made visible and measurable.
- The 0.5B model is trained to reason, **not** to call tools, so in agent mode it uses tools inconsistently. Stronger models (e.g. via Ollama or Claude) follow the tool protocol reliably.
- The Python sandbox is defence-in-depth for a local demo, not a security boundary for untrusted users. Production systems should use containers or microVMs.

## 🗺️ Roadmap

- [ ] Agentic RL: GRPO rollouts that include tool calls, so the model learns *when* to use tools
- [ ] Process reward model (reward each reasoning step, not just the final answer)
- [ ] vLLM for faster generation during training
- [ ] Larger base model (1.5B–3B) on a bigger GPU

## 👩‍💻 Author

**Preeti Rai**: AI Engineer · B.Tech CSE (AI), Medi-Caps University

## 📄 License

MIT
