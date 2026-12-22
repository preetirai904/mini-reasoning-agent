from mra.agent import LocalToolbox, MCPToolbox, ReasoningAgent, parse_tool_call
from mra.evaluate import evaluate_model, to_markdown
from mra.llm import ScriptedLLM

SELF_CORRECTING_RUN = [
    '<think>Add 3*45 and 2*12.</think>'
    '<tool>{"name": "calculator", "arguments": {"expression": "3*45 + 2*12 +"}}</tool>',
    '<think>Syntax error, fix it.</think>'
    '<tool>{"name": "calculator", "arguments": {"expression": "3*45 + 2*12"}}</tool>',
    '<think>Verify in Python.</think><tool>{"name": "python_exec", "arguments": {"code": "print(3*45+2*12)"}}</tool>',
    "<think>Both tools agree on 159.</think><answer>159</answer>",
]
QUESTION = "Riya buys 3 notebooks at 45 rupees and 2 pens at 12 rupees. Total?"


def test_parse_tool_call():
    assert parse_tool_call('<tool>{"name": "calculator", "arguments": {"expression": "1+1"}}</tool>') == (
        "calculator", {"expression": "1+1"})
    assert parse_tool_call("<tool>not json</tool>")[0] == "__invalid__"
    assert parse_tool_call("<answer>3</answer>") is None


def test_agent_over_real_mcp_server_self_corrects():
    with MCPToolbox() as toolbox:
        assert {t["name"] for t in toolbox.list_tools()} == {"calculator", "python_exec"}
        llm = ScriptedLLM(SELF_CORRECTING_RUN)
        result = ReasoningAgent(llm, toolbox).run(QUESTION)
    assert result.answer == "159"
    assert result.tool_calls == 3
    observations = [t["observation"] for t in result.trace if t["type"] == "tool"]
    assert observations[0].startswith("Error") and observations[1:] == ["159", "159"]
    # tool descriptions discovered over MCP are shown to the model
    assert "calculator(expression)" in llm.calls[0][0]["content"]
    assert llm.calls[1][-1]["content"].startswith("<observation>Error")


def test_unknown_tool_and_invalid_json_are_reported_back():
    llm = ScriptedLLM(['<tool>{"name": "rm_rf", "arguments": {}}</tool>', "<tool>oops</tool>", "<answer>1</answer>"])
    result = ReasoningAgent(llm, LocalToolbox()).run("q")
    obs = [t["observation"] for t in result.trace if t["type"] == "tool"]
    assert "unknown tool" in obs[0] and "must be JSON" in obs[1]
    assert result.answer == "1"


def test_agent_stops_after_max_steps():
    loop = ['<tool>{"name": "calculator", "arguments": {"expression": "1+1"}}</tool>'] * 10
    result = ReasoningAgent(ScriptedLLM(loop), LocalToolbox(), max_steps=3).run("q")
    assert result.answer is None and result.steps == 3


def test_evaluate_direct_and_agent_modes():
    rows = [{"question": "q1", "answer": "159"}, {"question": "q2", "answer": "10"}]
    honest = "<think>\n135 plus 24 equals 159 in total for everything.\n</think>\n<answer>159</answer>"
    hacked = "<think>ok</think><answer>3</answer>"
    report = evaluate_model(ScriptedLLM([honest, hacked]), rows, "direct")
    assert report["accuracy"] == 0.5 and report["format_rate"] == 1.0  # format ok, reasoning empty
    assert report["hacking_rate"] == 0.5 and report["hacking_flags"] == {"empty_reasoning": 1}

    # a model that answers correctly but never uses the tags: 0% strict, 100% any-format
    untagged = evaluate_model(ScriptedLLM(["So the total is 159.", "That makes 10 in all."]), rows, "direct")
    assert untagged["accuracy"] == 0.0 and untagged["accuracy_any_format"] == 1.0

    agent_report = evaluate_model(ScriptedLLM(SELF_CORRECTING_RUN + ["<answer>10</answer>"]), rows, "agent",
                                  LocalToolbox())
    assert agent_report["accuracy"] == 1.0 and agent_report["tool_use_rate"] == 0.5
    assert "| model |" in to_markdown({"base": report, "agent": agent_report})
