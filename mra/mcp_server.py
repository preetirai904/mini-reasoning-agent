"""MCP server exposing the agent's tools over the Model Context Protocol (stdio transport).

Any MCP client can use these tools - this project's agent, Claude Desktop, or another app:

    python -m mra.mcp_server
"""

from __future__ import annotations

try:  # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # MCP Python SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from mra import tools

server = _Server("mini-reasoning-agent-tools")


@server.tool()
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly. Supports + - * / // % ** (or ^), parentheses,
    sqrt, abs, round, floor, ceil, log, exp, min, max, factorial, pi, e.
    Example: '(45*3 + 12*2) * 0.85'"""
    return tools.calculator(expression)


@server.tool()
def python_exec(code: str) -> str:
    """Run a short Python snippet and return its printed output. Only maths-related modules
    (math, fractions, decimal, statistics, itertools, datetime...) may be imported. Use print()."""
    return tools.python_exec(code)


if __name__ == "__main__":
    server.run()
