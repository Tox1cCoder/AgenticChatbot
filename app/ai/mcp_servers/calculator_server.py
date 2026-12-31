import math
from collections.abc import Callable

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

mcp = FastMCP("Calculator")

_CALCULATION = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)


def _calculate(operation: Callable[[], float | complex], *operands: float) -> float | int:
    """The operation's finite real result, or ``ValueError`` saying why there is none."""
    if not all(math.isfinite(operand) for operand in operands):
        raise ValueError("Both numbers must be finite")
    try:
        result = operation()
    except ZeroDivisionError:
        raise ValueError("Cannot divide by zero") from None
    except OverflowError:
        raise ValueError("The result is too large to represent") from None
    if isinstance(result, complex):
        raise ValueError("A negative base with a fractional exponent has no real result")
    if not math.isfinite(result):
        raise ValueError("The result is too large to represent")
    return int(result) if float(result).is_integer() else result


@mcp.tool(annotations=_CALCULATION)
def add(a: float, b: float) -> float | int:
    """Add two numbers together"""
    return _calculate(lambda: a + b, a, b)


@mcp.tool(annotations=_CALCULATION)
def subtract(a: float, b: float) -> float | int:
    """Subtract b from a"""
    return _calculate(lambda: a - b, a, b)


@mcp.tool(annotations=_CALCULATION)
def multiply(a: float, b: float) -> float | int:
    """Multiply two numbers together"""
    return _calculate(lambda: a * b, a, b)


@mcp.tool(annotations=_CALCULATION)
def divide(a: float, b: float) -> float | int:
    """Divide a by b. Fails if b is zero."""
    return _calculate(lambda: a / b, a, b)


@mcp.tool(annotations=_CALCULATION)
def power(base: float, exponent: float) -> float | int:
    """Raise base to the power of exponent. Fails when there is no finite real result."""
    return _calculate(lambda: base**exponent, base, exponent)


if __name__ == "__main__":
    mcp.run(transport="stdio")
