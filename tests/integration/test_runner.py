"""Garantías de la fase 1, demostradas con un modelo simulado."""

import asyncio
import json
from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest
from fakes import FakeClient, message, text, tool_use
from pydantic import Field

from mars.core import AgentConfig, AgentRunner, Budget, BudgetLimits, StopReason, Tool, ToolInput, ToolRegistry
from mars.observability import Tracer


class LookupInput(ToolInput):
    key: str = Field(description="Clave a consultar.")


def make_registry(calls: list[str] | None = None, delay: float = 0.0) -> ToolRegistry:
    async def lookup(args: LookupInput) -> str:
        if calls is not None:
            calls.append(args.key)
        if delay:
            await asyncio.sleep(delay)
        return f"valor-de-{args.key}"

    return ToolRegistry([Tool("lookup", "Consulta un valor.", LookupInput, lookup)])


def make_runner(client, registry=None, limits=BudgetLimits(max_iterations=10), **cfg):
    tracer = Tracer()
    runner = AgentRunner(
        client=client,
        config=AgentConfig(name="test", model="claude-opus-5-5", system="Sistema estable.", **cfg),
        registry=registry if registry is not None else make_registry(),
        budget=Budget(limits),
        span=tracer.span("test"),
    )
    return runner, tracer


async def test_end_turn_returns_done_with_text():
    client = FakeClient([message(text("Respuesta final."))])
    runner, _ = make_runner(client)
    result = await runner.run("¿Pregunta?")
    assert result.stop is StopReason.DONE
    assert result.final_text == "Respuesta final."
    assert result.iterations == 1 and result.tool_calls == 0


async def test_tool_loop_feeds_results_back():
    client = FakeClient(
        [
            message(text("Consulto."), tool_use("tu1", "lookup", {"key": "a"}), stop_reason="tool_use"),
            message(text("El valor es valor-de-a.")),
        ]
    )
    runner, _ = make_runner(client)
    result = await runner.run("¿Cuánto vale a?")
    assert result.stop is StopReason.DONE and result.tool_calls == 1
    second = client.requests[1]["messages"]
    assert second[-1] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "valor-de-a"}],
    }
    # El turno del asistente se devuelve con sus bloques completos (historial append-only).
    assert [b.type for b in second[-2]["content"]] == ["text", "tool_use"]


async def test_parallel_tool_calls_run_concurrently_and_return_in_one_message():
    calls: list[str] = []
    client = FakeClient(
        [
            message(
                tool_use("tu1", "lookup", {"key": "a"}),
                tool_use("tu2", "lookup", {"key": "b"}),
                tool_use("tu3", "lookup", {"key": "c"}),
                stop_reason="tool_use",
            ),
            message(text("Listo.")),
        ]
    )
    runner, _ = make_runner(client, registry=make_registry(calls, delay=0.2))
    started = asyncio.get_running_loop().time()
    result = await runner.run("tres consultas")
    elapsed = asyncio.get_running_loop().time() - started
    assert result.tool_calls == 3
    assert elapsed < 0.5, "las tres herramientas deben ejecutarse en paralelo"
    results = client.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu1", "tu2", "tu3"]


async def test_loop_always_ends_at_max_iterations():
    # Un modelo que nunca deja de pedir herramientas.
    client = FakeClient(lambda p: message(tool_use(f"tu{len(p['messages'])}", "lookup", {"key": "x"}), stop_reason="tool_use"))
    runner, tracer = make_runner(client, limits=BudgetLimits(max_iterations=3))
    result = await runner.run("bucle")
    assert result.stop is StopReason.MAX_ITERATIONS
    assert result.iterations == 3 and len(client.requests) == 3
    assert tracer.of_type("agent_end")[0].payload["stop"] == "max_iterations"


async def test_tool_call_budget_returns_error_and_model_can_conclude():
    client = FakeClient(
        [
            message(
                tool_use("tu1", "lookup", {"key": "a"}),
                tool_use("tu2", "lookup", {"key": "b"}),
                stop_reason="tool_use",
            ),
            message(text("Concluyo con lo que tengo.")),
        ]
    )
    calls: list[str] = []
    runner, _ = make_runner(client, registry=make_registry(calls), limits=BudgetLimits(max_tool_calls=1))
    result = await runner.run("dos consultas")
    assert result.stop is StopReason.DONE
    assert calls == ["a"], "la segunda llamada no debe ejecutarse"
    blocked = client.requests[1]["messages"][-1]["content"][1]
    assert blocked["is_error"] is True and "límite" in blocked["content"]


async def test_invalid_tool_input_does_not_break_the_loop():
    client = FakeClient(
        [
            message(tool_use("tu1", "lookup", {"wrong": 1}), stop_reason="tool_use"),
            message(text("Me equivoqué de argumentos.")),
        ]
    )
    runner, tracer = make_runner(client)
    result = await runner.run("x")
    assert result.stop is StopReason.DONE
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True
    assert tracer.of_type("tool_result")[0].payload["is_error"] is True


async def test_refusal_is_explicit_stop():
    client = FakeClient([message(stop_reason="refusal", stop_details=SimpleNamespace(category="cyber"))])
    runner, _ = make_runner(client)
    result = await runner.run("x")
    assert result.stop is StopReason.REFUSED and result.detail == "cyber"


async def test_max_tokens_is_truncated_stop():
    client = FakeClient([message(text("Respuesta a medi"), stop_reason="max_tokens")])
    runner, _ = make_runner(client)
    result = await runner.run("x")
    assert result.stop is StopReason.TRUNCATED and result.final_text == "Respuesta a medi"


async def test_wall_clock_timeout_cancels_slow_model_call():
    client = FakeClient([message(text("tarde"))], delay=1.0)
    runner, _ = make_runner(client, limits=BudgetLimits(max_wall_seconds=0.1))
    result = await runner.run("x")
    assert result.stop is StopReason.TIMEOUT


async def test_cost_budget_stops_before_next_call():
    client = FakeClient(
        [
            message(tool_use("tu1", "lookup", {"key": "a"}), stop_reason="tool_use", input_tokens=1_000_000),
            message(text("no debería llegar")),
        ]
    )
    runner, _ = make_runner(client, limits=BudgetLimits(max_cost_usd=1.0))
    result = await runner.run("x")
    assert result.stop is StopReason.BUDGET and len(client.requests) == 1


async def test_api_error_is_reported_not_raised():
    error = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    client = FakeClient([error])
    runner, tracer = make_runner(client)
    result = await runner.run("x")
    assert result.stop is StopReason.ERROR
    assert tracer.of_type("model_error")


async def test_request_uses_strict_tools_cache_effort_and_fallbacks():
    client = FakeClient([message(text("ok"))])
    runner, _ = make_runner(client, effort="low")
    await runner.run("x")
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["output_config"] == {"effort": "low"}
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    assert req["tools"][0]["strict"] is True
    assert "tool_choice" not in req, "Opus 5.5 no admite tool_choice forzado"
    assert "thinking" not in req


async def test_request_prefix_is_identical_across_iterations():
    client = FakeClient(
        [
            message(tool_use("tu1", "lookup", {"key": "a"}), stop_reason="tool_use"),
            message(text("fin")),
        ]
    )
    runner, _ = make_runner(client)
    await runner.run("x")
    first, second = client.requests
    for key in ("model", "system", "tools", "output_config"):
        assert first[key] == second[key], f"{key} cambió entre iteraciones e invalidaría la caché"


async def test_trace_records_every_step(tmp_path):
    client = FakeClient(
        [
            message(tool_use("tu1", "lookup", {"key": "a"}), stop_reason="tool_use"),
            message(text("fin")),
        ]
    )
    runner, tracer = make_runner(client)
    tracer.sink = tmp_path / "trace.jsonl"
    await runner.run("x")
    types = [e.type for e in tracer.events]
    assert types == ["agent_start", "model_call", "tool_call", "tool_result", "model_call", "agent_end"]
    assert {e.trace_id for e in tracer.events} == {tracer.trace_id}
    lines = tracer.sink.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["type"] for line in lines] == types


async def test_no_tools_means_no_tools_param():
    client = FakeClient([message(text("ok"))])
    runner, _ = make_runner(client, registry=ToolRegistry())
    await runner.run("x")
    assert "tools" not in client.requests[0]


async def test_fallbacks_can_be_disabled():
    client = FakeClient([message(text("ok"))])
    runner, _ = make_runner(client, fallbacks=False)
    await runner.run("x")
    assert "fallbacks" not in client.requests[0] and "betas" not in client.requests[0]


@pytest.mark.parametrize("stop_reason", ["end_turn", "stop_sequence"])
async def test_other_stop_reasons_are_done(stop_reason):
    client = FakeClient([message(text("ok"), stop_reason=stop_reason)])
    runner, _ = make_runner(client)
    assert (await runner.run("x")).stop is StopReason.DONE
