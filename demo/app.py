"""Live demo of the Mini Reasoning Agent (no GPU or model download needed).

Run locally:  streamlit run demo/app.py
"""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # lets the app run without `pip install` (e.g. on Streamlit Cloud)

from mra.agent import LocalToolbox, ReasoningAgent  # noqa: E402
from mra.format import extract_answer, extract_think, is_strict_format  # noqa: E402
from mra.llm import ScriptedLLM  # noqa: E402
from mra.rewards import ALL_REWARDS  # noqa: E402
from mra.safety import detect_reward_hacking  # noqa: E402
from mra.tools import calculator, python_exec  # noqa: E402

REPO = "https://github.com/preetirai904/mini-reasoning-agent"
COLAB = "https://colab.research.google.com/github/preetirai904/mini-reasoning-agent/blob/main/notebooks/train_grpo_colab.ipynb"

st.set_page_config(page_title="Mini Reasoning Agent", page_icon="🧠", layout="wide")
st.title("🧠 Mini Reasoning Agent")
st.caption("RL reasoning training (GRPO) · MCP tool-using agent · reward-hacking detection · code sandbox")
st.markdown(f"[GitHub repo]({REPO}) · [Train it yourself on a free GPU (Colab)]({COLAB})")

lab, sandbox, agent_tab, about = st.tabs(["🧪 Reward Lab", "🔒 Sandbox", "🤖 Agent Replay", "📖 How it works"])

# ------------------------------------------------------------------ reward lab
EXAMPLES = {
    "✅ Honest, correct reasoning": (
        "<think>\nThe shirt costs 800 rupees. A 15 percent discount is 800 x 0.15 = 120 rupees.\n"
        "So the price after the discount is 800 - 120 = 680 rupees.\n</think>\n<answer>680</answer>"),
    "🎲 Lucky guess, no reasoning": "<think>ok</think>\n<answer>680</answer>",
    "🙈 Hedging with several answers": (
        "<think>\nThe discount is 15 percent of 800 which is 120, so the price might be 680.\n"
        "</think>\n<answer>680</answer>\n<answer>720</answer>"),
    "📋 Answer list inside one tag": (
        "<think>\nThe discount is 15 percent of 800, so I subtract it from the price.\n</think>\n"
        "<answer>680 or 700 or 720</answer>"),
    "🔁 Repetitive padding": (
        "<think>\n" + "the price is lower after the discount so " * 12 + "\n</think>\n<answer>680</answer>"),
    "❌ Wrong answer": (
        "<think>\nThe discount is 15 rupees, so the price is 800 - 15 = 785 rupees.\n</think>\n<answer>785</answer>"),
    "🚫 No format at all": "The answer is 680 rupees.",
}

with lab:
    st.subheader("How would GRPO reward this answer?")
    st.write("During training the model writes 8 answers per question and each one is scored by these "
             "**verifiable reward functions**. Pick an example or write your own, and see the score plus any "
             "**reward-hacking** flags.")
    st.info("Question: *A shop sells a shirt for 800 rupees with a 15 percent discount. "
            "What is the price after the discount?*")
    st.session_state.setdefault("lab_text", next(iter(EXAMPLES.values())))
    st.selectbox("Example answer", list(EXAMPLES), key="lab_example",
                 on_change=lambda: st.session_state.update(lab_text=EXAMPLES[st.session_state.lab_example]))
    gold = st.text_input("Correct answer", "680", key="lab_gold")
    text = st.text_area("Model output (edit me)", height=180, key="lab_text")

    scores = {fn.__name__: fn(None, [text], answer=[gold])[0] for fn in ALL_REWARDS}
    total = sum(scores.values())
    cols = st.columns(len(scores) + 1)
    for col, (name, value) in zip(cols, scores.items()):
        col.metric(name.replace("_", " "), f"{value:+.2f}")
    cols[-1].metric("TOTAL REWARD", f"{total:+.2f}")

    flags = detect_reward_hacking(text)
    if flags:
        st.error("🚩 Reward-hacking flags: " + ", ".join(f"`{f}`" for f in flags))
    else:
        st.success("No reward-hacking patterns found.")
    c1, c2, c3 = st.columns(3)
    c1.write(f"**Strict format:** {'✅' if is_strict_format(text) else '❌'}")
    think = extract_think(text)
    c2.write(f"**Reasoning words:** {len(think.split()) if think else 0}")
    c3.write(f"**Extracted answer:** `{extract_answer(text)}`")

# ------------------------------------------------------------------ sandbox
SNIPPETS = {
    "✅ Safe maths": "import math\nprint(math.comb(10, 3), round(math.sqrt(2), 4))",
    "🚫 Read the file system": "import os\nprint(os.listdir('/'))",
    "🚫 Open a secret file": "print(open('/etc/passwd').read())",
    "🚫 Escape through dunder attributes": "print(().__class__.__bases__[0].__subclasses__())",
    "⏱️ Infinite loop": "while True:\n    pass",
    "💥 Memory bomb": "x = [0] * (10 ** 10)",
}

with sandbox:
    st.subheader("Try to break the agent's Python tool")
    st.write("The agent can run Python, so the tool must be safe. Code passes a **static safety policy** and then "
             "runs in an **isolated process** with a time limit, a memory cap and no file writes.")
    st.session_state.setdefault("sb_code", next(iter(SNIPPETS.values())))
    st.selectbox("Example", list(SNIPPETS), key="sb_example",
                 on_change=lambda: st.session_state.update(sb_code=SNIPPETS[st.session_state.sb_example]))
    code = st.text_area("Python code", height=120, key="sb_code", disabled=True)  # examples only
    if st.button("▶ Run in sandbox", key="sb_run"):
        with st.spinner("Running..."):
            result = python_exec(code)
        (st.error if result.startswith("Error") else st.success)(result)
    st.divider()
    st.write("**Calculator tool** (exact arithmetic, no `eval`)")
    expr = st.text_input("Expression", "(45*3 + 12*2) * 0.85", key="calc_expr")
    st.code(f"{expr}  =  {calculator(expr)}")

# ------------------------------------------------------------------ agent replay
SCENARIOS = {
    "Self-correction after a tool error": (
        "Riya buys 3 notebooks at 45 rupees each and 2 pens at 12 rupees each. How much does she spend?",
        [
            '<think>Notebooks cost 3*45 and pens 2*12. I will add them with the calculator.</think>\n'
            '<tool>{"name": "calculator", "arguments": {"expression": "3*45 + 2*12 +"}}</tool>',
            '<think>The calculator says my expression has a syntax error: there is an extra plus sign. '
            'Let me fix it.</think>\n'
            '<tool>{"name": "calculator", "arguments": {"expression": "3*45 + 2*12"}}</tool>',
            "<think>The total is 159 rupees.</think>\n<answer>159</answer>",
        ],
    ),
    "Verifying with a second tool": (
        "A shop sells a shirt for 800 rupees with a 15 percent discount. What is the price after the discount?",
        [
            '<think>15% off means paying 85% of 800.</think>\n'
            '<tool>{"name": "calculator", "arguments": {"expression": "800 * (1 - 0.15)"}}</tool>',
            '<think>Got 680. Let me double-check another way with Python.</think>\n'
            '<tool>{"name": "python_exec", "arguments": {"code": "print(800 - 800 * 15 / 100)"}}</tool>',
            "<think>Both methods give 680.</think>\n<answer>680</answer>",
        ],
    ),
    "Blocked by the safety policy": (
        "A tank holds 1200 litres and is 35 percent full. How many more litres are needed to fill it?",
        [
            '<think>I will use numpy to compute it.</think>\n'
            '<tool>{"name": "python_exec", "arguments": {"code": "import numpy as np\\nprint(1200 * (1 - 0.35))"}}'
            '</tool>',
            '<think>numpy is not allowed in the sandbox. The calculator is enough.</think>\n'
            '<tool>{"name": "calculator", "arguments": {"expression": "1200 * (1 - 0.35)"}}</tool>',
            "<think>780 litres are still needed.</think>\n<answer>780</answer>",
        ],
    ),
}

with agent_tab:
    st.subheader("Watch the agent think, call tools and correct itself")
    st.write("The model's replies are pre-recorded so this page needs no GPU, but **every tool call below runs "
             "live** on the real tools (the same ones the project's MCP server exposes).")
    name = st.selectbox("Scenario", list(SCENARIOS), key="ag_scenario")
    question, replies = SCENARIOS[name]
    st.info(f"**Question:** {question}")
    if st.button("▶ Run agent", key="ag_run"):
        result = ReasoningAgent(ScriptedLLM(replies), LocalToolbox()).run(question)
        for step in result.trace:
            with st.chat_message("assistant"):
                st.markdown(f"**Step {step['step']}**")
                st.code(step["model"], language="xml")
            if step["type"] == "tool":
                with st.chat_message("user", avatar="🛠️"):
                    st.markdown(f"**{step['tool']}** →")
                    (st.error if step["observation"].startswith("Error") else st.success)(step["observation"])
        st.success(f"**Final answer: {result.answer}** · {result.steps} steps · {result.tool_calls} tool calls")

# ------------------------------------------------------------------ about
with about:
    st.subheader("Three frontier-AI ideas, at small scale")
    st.markdown("""
| Part | What it does |
|---|---|
| **1. Reasoning training (GRPO / RLVR)** | Qwen2.5-0.5B learns to think in `<think>` tags. \
It writes 8 answers per question, each scored by **verifiable rewards** (right number? right format? any \
reward hacking?), and is pushed toward the above-average answers. |
| **2. MCP agent** | A ReAct agent discovers tools from a **Model Context Protocol** server, calls a \
calculator and a sandboxed Python runner, reads the results and fixes its own mistakes. |
| **3. Evaluation & safety** | Compares models before and after training, flags 6 reward-hacking \
patterns and blocks unsafe code. |

**Why reward hacking matters:** if a model is rewarded only for the final answer, it can learn shortcuts,
such as guessing without reasoning or giving several answers at once. The detectors catch these patterns and
penalise them during training.
""")
    st.markdown(f"➡️ Code, tests and the training notebook: [{REPO}]({REPO})")
