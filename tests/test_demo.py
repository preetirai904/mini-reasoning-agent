"""Run the Streamlit demo headlessly and click through every tab (skipped if Streamlit is absent)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "demo" / "app.py")


def _app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def test_reward_lab_scores_every_example():
    at = _app()
    box = at.selectbox(key="lab_example")
    for option in box.options:
        box.set_value(option).run()
        assert not at.exception
        total = [m for m in at.metric if m.label == "TOTAL REWARD"][0].value
        if option.startswith("✅"):
            assert total == "+2.75"
            assert any("No reward-hacking" in s.value for s in at.success)
        if option.startswith("🎲"):
            assert any("empty_reasoning" in e.value for e in at.error)


@pytest.mark.parametrize("example, expected", [
    ("✅ Safe maths", "120 1.4142"),
    ("🚫 Read the file system", "blocked by safety policy"),
    ("💥 Memory bomb", "MemoryError"),
])
def test_sandbox_tab(example, expected):
    at = _app()
    at.selectbox(key="sb_example").set_value(example).run()
    at.button(key="sb_run").click().run()
    shown = [x.value for x in list(at.success) + list(at.error)]
    assert any(expected in s for s in shown), shown


@pytest.mark.parametrize("scenario, answer", [
    ("Self-correction after a tool error", "159"),
    ("Verifying with a second tool", "680"),
    ("Blocked by the safety policy", "780"),
])
def test_agent_replay_runs_real_tools(scenario, answer):
    at = _app()
    at.selectbox(key="ag_scenario").set_value(scenario).run()
    at.button(key="ag_run").click().run()
    assert not at.exception
    assert any(f"Final answer: {answer}" in s.value for s in at.success)
    tool_errors = [e.value for e in at.error if e.value.startswith("Error")]
    assert bool(tool_errors) == (scenario != "Verifying with a second tool")
