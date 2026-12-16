import asyncio

import pytest
from pydantic import Field

from mars.core import Tool, ToolInput, ToolRegistry


class EchoInput(ToolInput):
    text: str = Field(description="Texto a devolver.")
    times: int = Field(description="Repeticiones.")


async def echo(args: EchoInput) -> str:
    return args.text * args.times


async def boom(args: EchoInput) -> str:
    raise RuntimeError("fallo interno")


async def slow(args: EchoInput) -> str:
    await asyncio.sleep(5)
    return "tarde"


def make(name="echo", handler=echo, **kw) -> Tool:
    return Tool(name=name, description="Herramienta de prueba.", input_model=EchoInput, handler=handler, **kw)


def test_definition_is_strict_and_closed():
    d = make().definition()
    assert d["strict"] is True
    assert d["input_schema"]["additionalProperties"] is False
    assert set(d["input_schema"]["required"]) == {"text", "times"}
    assert "title" not in d["input_schema"]


def test_definitions_are_sorted_for_stable_cache_prefix():
    reg = ToolRegistry([make("zeta"), make("alpha")])
    assert [d["name"] for d in reg.definitions()] == ["alpha", "zeta"]


def test_duplicate_tool_rejected():
    with pytest.raises(ValueError):
        ToolRegistry([make(), make()])


def test_subset_isolates_tools():
    reg = ToolRegistry([make("a"), make("b")])
    assert reg.subset(["a"]).names() == ["a"]
    with pytest.raises(KeyError):
        reg.subset(["c"])


async def test_execute_ok():
    out = await ToolRegistry([make()]).execute("t1", "echo", {"text": "ab", "times": 2})
    assert (out.content, out.is_error) == ("abab", False)
    assert out.to_block() == {"type": "tool_result", "tool_use_id": "t1", "content": "abab"}


async def test_unknown_tool_is_error_result():
    out = await ToolRegistry([make()]).execute("t1", "nope", {})
    assert out.is_error and "desconocida" in out.content
    assert out.to_block()["is_error"] is True


@pytest.mark.parametrize(
    "bad_input",
    [{"text": "a"}, {"text": "a", "times": "x"}, {"text": "a", "times": 1, "extra": True}],
)
async def test_invalid_arguments_are_error_result(bad_input):
    out = await ToolRegistry([make()]).execute("t1", "echo", bad_input)
    assert out.is_error and "argumentos inválidos" in out.content


async def test_handler_exception_is_error_result():
    out = await ToolRegistry([make(handler=boom)]).execute("t1", "echo", {"text": "a", "times": 1})
    assert out.is_error and "RuntimeError" in out.content


async def test_timeout_is_error_result():
    reg = ToolRegistry([make(handler=slow, timeout_seconds=0.05)])
    out = await reg.execute("t1", "echo", {"text": "a", "times": 1})
    assert out.is_error and "tiempo máximo" in out.content


async def test_remaining_budget_caps_tool_timeout():
    reg = ToolRegistry([make(handler=slow, timeout_seconds=30)])
    out = await reg.execute("t1", "echo", {"text": "a", "times": 1}, max_seconds=0.05)
    assert out.is_error


async def test_large_results_are_truncated():
    reg = ToolRegistry([make(max_result_chars=10)])
    out = await reg.execute("t1", "echo", {"text": "x", "times": 100})
    assert out.content.startswith("x" * 10) and "truncado" in out.content
