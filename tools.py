"""
Tool registry for the simple agent.

Each tool is defined as a dict with:
  - name: unique identifier
  - description: what the tool does (sent to the LLM)
  - parameters: JSON Schema describing arguments
  - func: the actual Python callable

This mirrors OpenAI's function-calling format, which is why the agent
can talk to any OpenAI-compatible API.
"""

from __future__ import annotations
import math
from datetime import datetime, timezone
from simpleeval import simple_eval


# ---------------------------------------------------------------------------
# Individual tool implementations
# ---------------------------------------------------------------------------

def _calculator(expression: str) -> str:
    """Evaluate a mathematical expression with a restricted evaluator."""
    names = {"pi": math.pi, "e": math.e}
    functions = {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "pow": pow, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "log": math.log, "log10": math.log10,
    }
    try:
        return str(simple_eval(expression, names=names, functions=functions))
    except Exception as exc:
        return f"Error: {exc}"


def _get_current_time() -> str:
    """Return the current UTC date and time."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "calculator",
        "description": (
            "Evaluate a mathematical expression. "
            "Supports +, -, *, /, **, sqrt(), sin(), cos(), log(), pi, e."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to evaluate (e.g. 'sin(pi/4) + 2**3').",
                },
            },
            "required": ["expression"],
        },
        "func": _calculator,
    },
    {
        "name": "get_current_time",
        "description": "Return the current UTC date and time.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
        "func": _get_current_time,
    },
]


def get_tool(name: str) -> dict | None:
    """Look up a tool by name."""
    for tool in TOOLS:
        if tool["name"] == name:
            return tool
    return None


def execute_tool(tool_name: str, arguments: dict) -> str:
    """Find and execute a tool, returning its result as a string."""
    tool = get_tool(tool_name)
    if tool is None:
        return f"Error: unknown tool '{tool_name}'"
    if not isinstance(arguments, dict):
        return f"Error: arguments for '{tool_name}' must be an object"

    try:
        result = tool["func"](**arguments)
        return str(result)
    except TypeError as exc:
        return f"Error: invalid arguments for '{tool_name}': {exc}"
    except Exception as exc:
        return f"Error executing '{tool_name}': {exc}"


def get_tool_definitions(tools: list[dict]) -> list[dict]:
    """Return only the JSON-serializable parts of each tool definition.

    The LLM needs name, description, and parameters — but not the 'func'
    (which is a Python callable and not JSON-serializable).
    """
    return [
        {k: v for k, v in t.items() if k != "func"}
        for t in tools
    ]
