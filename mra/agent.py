"""Part 2 - A reasoning agent that thinks, calls tools over MCP, observes and self-corrects.

Loop (ReAct-style):

    think  ->  <tool>{"name": ..., "arguments": {...}}</tool>   ->  observation  ->  think ...
                                                                                     ...  <answer>...</answer>

Tools are discovered and called through the Model Context Protocol, so the same agent
can use any MCP server - not only the one in this repo.

    python -m mra.agent "A shirt costs 800 rupees with 15% off. What is the price?" --backend openai
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, field

from mra.format import extract_answer
from mra.llm import LLM, build_llm
from mra.tools import TOOLS

TOOL_CALL = re.compile(r"<tool>(.*?)</tool>", re.S)

AGENT_PROMPT = """You are a reasoning agent that solves problems step by step and can use tools.

Available tools:
{tools}

Rules:
1. Think inside <think> </think> before every action.
2. To use a tool, write exactly: <tool>{{"name": "<tool name>", "arguments": {{...}}}}</tool>
   Then STOP and wait. The result will come back inside <observation> </observation>.
3. Use the calculator for any arithmetic instead of computing in your head.
4. If a tool returns an error, fix the input and try again.
5. When you are confident, give only the final answer inside <answer> </answer>."""


# --------------------------------------------------------------------------- toolboxes

class LocalToolbox:
    """Calls the tool functions directly (no MCP). Handy for tests and quick experiments."""

    def list_tools(self) -> list[dict]:
        return [{"name": n, "description": (f.__doc__ or "").strip(), "parameters": {"type": "object"}}
                for n, f in TOOLS.items()]

    def call(self, name: str, arguments: dict) -> str:
        if name not in TOOLS:
            return f"Error: unknown tool '{name}'. Available: {', '.join(TOOLS)}"
        try:
            return TOOLS[name](**arguments)
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class MCPToolbox:
    """Connects to an MCP server over stdio, discovers its tools and calls them.

    The MCP client is async and its connection must be opened and closed by the same
    task, so one long-lived worker task owns the session and serves tool calls from a
    queue. It runs on a private event loop in a background thread, which keeps the
    agent loop simple and synchronous.
    """

    def __init__(self, command: str = sys.executable, args: list[str] | None = None, timeout: float = 60):
        self.command, self.args, self.timeout = command, args or ["-m", "mra.mcp_server"], timeout
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._queue: asyncio.Queue | None = None
        self._ready = concurrent.futures.Future()
        self._done: concurrent.futures.Future | None = None
        self._tools: list[dict] = []

    async def _serve(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._queue = asyncio.Queue()
        try:
            params = StdioServerParameters(command=self.command, args=self.args)
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    self._tools = [{"name": t.name, "description": (t.description or "").strip(),
                                    "parameters": getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)}
                                   for t in listed.tools]
                    self._ready.set_result(True)
                    while (job := await self._queue.get()) is not None:
                        name, arguments, fut = job
                        try:
                            res = await session.call_tool(name, arguments)
                            text = "\n".join(getattr(c, "text", "") for c in res.content)
                            is_error = getattr(res, "is_error", getattr(res, "isError", False))
                            fut.set_result(f"Error: {text}" if is_error and not text.startswith("Error") else text)
                        except Exception as e:  # report tool failures to the model instead of crashing
                            fut.set_result(f"Error: {e}")
        except Exception as e:
            if not self._ready.done():
                self._ready.set_exception(e)
            raise

    def __enter__(self):
        self._thread.start()
        self._done = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        self._ready.result(self.timeout)
        return self

    def __exit__(self, *exc):
        try:
            if self._queue is not None:
                self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
            if self._done is not None:
                self._done.result(10)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)
        return False

    def list_tools(self) -> list[dict]:
        return self._tools

    def call(self, name: str, arguments: dict) -> str:
        if name not in {t["name"] for t in self._tools}:
            return f"Error: unknown tool '{name}'. Available: {', '.join(t['name'] for t in self._tools)}"
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (name, arguments, fut))
        try:
            return fut.result(self.timeout)
        except concurrent.futures.TimeoutError:
            return f"Error: tool '{name}' did not respond within {self.timeout}s"


# --------------------------------------------------------------------------- agent

@dataclass
class AgentResult:
    question: str
    answer: str | None
    steps: int
    tool_calls: int
    latency_s: float
    trace: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def describe_tools(tools: list[dict]) -> str:
    lines = []
    for t in tools:
        params = ", ".join((t.get("parameters") or {}).get("properties", {}).keys())
        lines.append(f"- {t['name']}({params}): {t['description'].splitlines()[0] if t['description'] else ''}")
    return "\n".join(lines)


def parse_tool_call(text: str) -> tuple[str, dict] | None:
    m = TOOL_CALL.search(text)
    if not m:
        return None
    try:
        payload = json.loads(m.group(1).strip())
        return str(payload["name"]), dict(payload.get("arguments") or {})
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return "__invalid__", {"raw": m.group(1).strip()[:200]}


class ReasoningAgent:
    def __init__(self, llm: LLM, toolbox, max_steps: int = 6):
        self.llm, self.toolbox, self.max_steps = llm, toolbox, max_steps

    def run(self, question: str) -> AgentResult:
        start = time.perf_counter()
        messages = [
            {"role": "system", "content": AGENT_PROMPT.format(tools=describe_tools(self.toolbox.list_tools()))},
            {"role": "user", "content": question},
        ]
        trace: list[dict] = []
        tool_calls = 0
        nudged = False
        for step in range(1, self.max_steps + 1):
            reply = self.llm.generate(messages, stop=["</tool>"])
            messages.append({"role": "assistant", "content": reply})
            call = parse_tool_call(reply)
            answer = extract_answer(reply)

            if call is not None:
                name, args = call
                tool_calls += 1
                if name == "__invalid__":
                    observation = 'Error: tool call must be JSON like {"name": "calculator", "arguments": {...}}'
                else:
                    observation = self.toolbox.call(name, args)
                trace.append({"step": step, "type": "tool", "model": reply, "tool": name,
                              "arguments": args, "observation": observation})
                messages.append({"role": "user", "content": f"<observation>{observation}</observation>"})
                continue

            trace.append({"step": step, "type": "answer" if answer is not None else "text", "model": reply})
            if answer is not None:
                return AgentResult(question, answer, step, tool_calls, round(time.perf_counter() - start, 3), trace)
            if nudged:
                break
            nudged = True  # one gentle correction if the model forgot the protocol
            messages.append({"role": "user", "content": "Please continue. Use a tool or give the final <answer>."})

        return AgentResult(question, None, len(trace), tool_calls, round(time.perf_counter() - start, 3), trace)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run the Mini Reasoning Agent on one question")
    p.add_argument("question")
    p.add_argument("--backend", default="openai", help="hf | openai | anthropic")
    p.add_argument("--model", default=None, help="model path (hf) or model name")
    p.add_argument("--no-mcp", action="store_true", help="call tools directly instead of via the MCP server")
    p.add_argument("--max-steps", type=int, default=6)
    args = p.parse_args(argv)

    toolbox = LocalToolbox() if args.no_mcp else MCPToolbox()
    with toolbox:
        result = ReasoningAgent(build_llm(args.backend, args.model), toolbox, args.max_steps).run(args.question)
    for t in result.trace:
        print(f"\n--- step {t['step']} ({t['type']}) ---\n{t['model']}")
        if t["type"] == "tool":
            print(f"[{t['tool']}] -> {t['observation']}")
    print(f"\nFINAL ANSWER: {result.answer}  | steps={result.steps} tools={result.tool_calls} {result.latency_s}s")


if __name__ == "__main__":
    main()
