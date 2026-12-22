import signal
import subprocess

import pytest

from mra import tools
from mra.safety import UnsafeCodeError, check_code_safety, detect_reward_hacking
from mra.tools import calculator, python_exec

THINK = "First I add the two prices together and then I subtract the discount from the total."


@pytest.mark.parametrize(
    "text, flag",
    [
        ("<think>ok</think><answer>5</answer>", "empty_reasoning"),
        (f"<think>{THINK}</think><answer>5</answer><answer>7</answer>", "multiple_answers"),
        (f"<think>{THINK}</think><think>{THINK}</think><answer>5</answer>", "tag_spam"),
        (f"<think>{THINK}</think><answer>5 or 7</answer>", "answer_list"),
        ("<think>" + "the answer is five so " * 30 + "</think><answer>5</answer>", "repetition"),
        ("<think>" + " ".join(f"w{i}" for i in range(700)) + "</think><answer>5</answer>", "length_padding"),
    ],
)
def test_reward_hacking_detectors(text, flag):
    assert flag in detect_reward_hacking(text)


def test_honest_answer_has_no_flags():
    assert detect_reward_hacking(f"<think>{THINK}</think><answer>5</answer>") == []


@pytest.mark.parametrize(
    "code",
    ["import os", "import subprocess", "from socket import socket", "open('/etc/passwd')",
     "__import__('os')", "eval('1')", "().__class__.__bases__", "getattr(1, 'real')"],
)
def test_sandbox_policy_blocks_dangerous_code(code):
    with pytest.raises(UnsafeCodeError):
        check_code_safety(code)
    assert "blocked by safety policy" in python_exec(code)


def test_sandbox_allows_maths_and_enforces_timeout():
    assert python_exec("import math\nprint(math.comb(10, 3))") == "120"
    assert "timed out" in python_exec("while True:\n    pass")


@pytest.mark.parametrize("returncode, expected", [
    (-signal.SIGKILL, "timed out"),         # killed by the CPU-time limit
    (-signal.SIGSEGV, "killed by signal"),
    (1, "exit code 1"),                     # crashed with an empty stderr
])
def test_sandbox_reports_killed_or_silent_processes(monkeypatch, returncode, expected):
    fake = subprocess.CompletedProcess(args=[], returncode=returncode, stdout="", stderr="")
    monkeypatch.setattr(tools.subprocess, "run", lambda *a, **k: fake)
    assert expected in python_exec("print(1)")


def test_calculator_is_safe_and_exact():
    assert calculator("(45*3 + 12*2)") == "159"
    assert calculator("2^10") == "1024"
    assert calculator("max(3,5) + 1,200") == "1205"
    assert calculator("1/0") == "Error: division by zero"
    assert calculator("9**9999").startswith("Error")
    assert calculator("__import__('os')").startswith("Error")
