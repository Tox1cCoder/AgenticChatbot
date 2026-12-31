"""The calculator answers with a finite real number, or says why there is none."""

import math

import pytest

from app.ai.mcp_servers import calculator_server as calc
from tests.tool_call_support import call_bundled_tool


def test_integral_results_are_compacted_to_int():
    assert calc.add(2.0, 3.0) == 5 and isinstance(calc.add(2.0, 3.0), int)
    assert calc.subtract(2.0, 3.0) == -1
    assert calc.divide(7.0, 2.0) == 3.5
    assert calc.power(2.0, 10.0) == 1024
    assert calc.power(2.0, -1.0) == 0.5


@pytest.mark.parametrize(
    ("operation", "operands"),
    [
        (calc.add, (1.7e308, 1.7e308)),
        (calc.subtract, (-1.7e308, 1.7e308)),
        (calc.multiply, (1e308, 10.0)),
        (calc.divide, (1e308, 0.1)),
        (calc.power, (10.0, 400.0)),
    ],
)
def test_a_result_too_large_for_a_number_is_an_error(operation, operands):
    with pytest.raises(ValueError, match="too large"):
        operation(*operands)


@pytest.mark.parametrize(("operation", "operands"), [(calc.divide, (1.0, 0.0)),
                                                     (calc.power, (0.0, -1.0))])
def test_dividing_by_zero_is_an_error(operation, operands):
    with pytest.raises(ValueError, match="divide by zero"):
        operation(*operands)


def test_a_power_with_no_real_result_is_an_error():
    """Python answers ``(-8) ** (1/3)`` with a complex number."""
    with pytest.raises(ValueError, match="no real result"):
        calc.power(-8.0, 1 / 3)


@pytest.mark.parametrize("operand", [math.inf, -math.inf, math.nan])
@pytest.mark.parametrize(
    "operation", [calc.add, calc.subtract, calc.multiply, calc.divide, calc.power]
)
def test_operands_have_to_be_finite(operation, operand):
    with pytest.raises(ValueError, match="finite"):
        operation(operand, 1.0)


@pytest.mark.asyncio
async def test_a_failed_calculation_is_a_failed_call():
    failed, text = await call_bundled_tool(calc.mcp, "divide", {"a": 1, "b": 0})

    assert failed
    assert "divide by zero" in text


@pytest.mark.asyncio
async def test_every_calculation_says_it_only_reads():
    tools = await calc.mcp.list_tools()

    assert {tool.name for tool in tools} == {"add", "subtract", "multiply", "divide", "power"}
    assert all(tool.annotations and tool.annotations.readOnlyHint for tool in tools)
