"""Tools the agent can call. They are exposed to the agent through an MCP server (mra.mcp_server).

* calculator  - exact arithmetic via a whitelisted AST evaluator (no eval())
* python_exec - runs short Python snippets in an isolated subprocess with a timeout,
                memory/CPU limits and a static safety policy (mra.safety)
"""

from __future__ import annotations

import ast
import math
import operator
import os
import re
import signal
import subprocess
import sys
import tempfile

from mra.safety import UnsafeCodeError, check_code_safety

# ------------------------------------------------------------------ calculator

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
          "log": math.log, "log10": math.log10, "exp": math.exp, "sin": math.sin, "cos": math.cos,
          "tan": math.tan, "min": min, "max": max, "factorial": math.factorial}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        args = [_eval(a) for a in node.args]
        if node.func.id == "factorial" and args and args[0] > 100:
            raise ValueError("factorial argument too large")
        return _FUNCS[node.func.id](*args)
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly, e.g. '(45*3 + 12*2) * 0.85' or 'sqrt(256)'."""
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expression.replace("^", "**")).strip()  # 1,200 -> 1200
    if len(expr) > 200:
        return "Error: expression too long"
    try:
        result = _eval(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        return "Error: division by zero"
    except (ValueError, SyntaxError, TypeError, OverflowError) as e:
        return f"Error: {e}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    if isinstance(result, float):
        result = round(result, 10)
    return str(result)


# ------------------------------------------------------------------ python sandbox

TIMEOUT_S = 5
MAX_OUTPUT = 2000


def _limit_resources():  # runs in the child process before the code starts (POSIX only)
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S + 1, TIMEOUT_S + 1))  # wall-clock timeout fires first
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))      # cannot write files
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))     # cannot fork-bomb


def python_exec(code: str) -> str:
    """Run a short Python snippet (maths only: math, fractions, statistics...) and return what it prints."""
    try:
        check_code_safety(code)
    except UnsafeCodeError as e:
        return f"Error: blocked by safety policy ({e})"
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", code],   # isolated mode: no site-packages, no user env
                capture_output=True, text=True, timeout=TIMEOUT_S, cwd=tmp,
                env={"PATH": os.environ.get("PATH", "")},
                preexec_fn=_limit_resources if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return f"Error: timed out after {TIMEOUT_S}s"
    return _format_result(proc)


_CPU_KILL_SIGNALS = {s for s in (getattr(signal, "SIGXCPU", None), getattr(signal, "SIGKILL", None)) if s}


def _format_result(proc: subprocess.CompletedProcess) -> str:
    if proc.returncode < 0:  # killed by a signal, e.g. the CPU-time limit
        if -proc.returncode in _CPU_KILL_SIGNALS:
            return f"Error: timed out after {TIMEOUT_S}s (CPU limit)"
        return f"Error: process killed by signal {-proc.returncode}"
    out = proc.stdout or ""
    if proc.returncode:
        err = (proc.stderr or "").strip().splitlines()
        out += f"\nError: {err[-1] if err else f'exit code {proc.returncode}'}"
    out = out.strip() or "(no output - use print() to show results)"
    return out[:MAX_OUTPUT]


TOOLS = {"calculator": calculator, "python_exec": python_exec}
