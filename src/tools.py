"""Tool definitions for the agent."""

import ast
import datetime
from typing import Any

from langchain_core.tools import tool


def _safe_eval_math(expression: str) -> float:
    """Safely evaluate a basic arithmetic expression."""
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.FloorDiv,
        ast.Load,
    )
    parsed = ast.parse(expression, mode="eval")
    for node in ast.walk(parsed):
        if not isinstance(node, allowed_nodes):
            raise ValueError("Unsupported expression")
    return eval(compile(parsed, "<calculator>", "eval"), {"__builtins__": {}}, {})


def run_calculator(expression: str) -> str:
    """Run calculator tool logic."""
    try:
        result = _safe_eval_math(expression)
        return str(result)
    except Exception as exc:
        return f"Error: {str(exc)}"


def get_current_info_text() -> str:
    """Return current system information."""
    return f"Current time: {datetime.datetime.now().isoformat()}"


@tool
def calculator(expression: str) -> str:
    """
    Calculate a mathematical expression.
    
    Args:
        expression: A mathematical expression (e.g., "2 + 2")
        
    Returns:
        The result of the calculation
    """
    return run_calculator(expression)


@tool
def get_current_info() -> str:
    """
    Get current system information.
    
    Returns:
        Current system information
    """
    return get_current_info_text()


tools = [calculator, get_current_info]


def execute_tool_action(tool_name: str, tool_input: Any) -> str:
    """Execute a named local tool action."""
    normalized = (tool_name or "").strip().lower()

    if normalized == "calculator":
        expression = str(tool_input or "")
        return run_calculator(expression)

    if normalized == "get_current_info":
        return get_current_info_text()

    return f"Error: Unknown tool '{tool_name}'"
