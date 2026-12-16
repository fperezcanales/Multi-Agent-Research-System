"""Garantías de la fase 2: coordinador y subagentes aislados, con modelo simulado."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from fakes import FakeClient, message, text, tool_use

from mars.agents import Coordinator, CoordinatorSettings, SubagentSettings
from mars.core import BudgetLimits, StopReason
from mars.observability import Tracer
from mars.tools.fetch import FetchInput

QUESTION = "¿Cómo se organiza un sistema multiagente de investigación? PREGUNTA-ORIGINAL"

PAGES = {
    "https://a.org/coord": "Introducción. Los coordinadores reparten el trabajo entre subagentes especializados. SECRETO-PAGINA-A",
    "https://b.org/par": "Resumen. La ejecución en paralelo reduce la latencia total del sistema. SECRETO-PAGINA-B",
}

PLAN = {
    "aspects": [
        {"id": "A1", "description": "Cómo se reparte el trabajo"},
        {"id": "A2", "description": "Efecto del paralelismo"},
    ],
    "tasks": [
        {"id": "T1", "objective": "Investiga COORDINACION: cómo reparte el trabajo un coordinador.", "aspects": ["A1"]},
        {"id": "T2", "objective": "Investiga PARALELISMO: efecto en la latencia.", "aspects": ["A2"]},
    ],
}

Behavior = Callable[[list[dict[str, Any]]], Any]


async def fake_fetch(args: FetchInput) -> str:
    return PAGES[args.url]


def evidence_id_in(messages: list[dict[str, Any]]) -> str:
    for result in messages[-1]["content"]:
        match = re.search(r"evidence_id: (E\d+)", result["content"])
        if match:
            return match.group(1)
    raise AssertionError("no hay evidence_id en el último tool_result")


def researcher(url: str, quote: str, *, cite: str | None = None) -> Behavior:
    """Subagente correcto: lee una URL, entrega un hallazgo citado y termina."""

    def step(messages):
        n = len(messages)
        if n == 1:
            return message(tool_use("s-fetch", "fetch_url", {"url": url}), stop_reason="tool_use")
        if n == 3:
            ev = cite or evidence_id_in(messages)
            finding = {"claim": quote, "evidence_id": ev, "quote": quote, "confidence": "high"}
            return message(tool_use("s-submit", "submit_findings", {"findings": [finding]}), stop_reason="tool_use")
        return message(text("Resumen del subagente."))

    return step


def coordinator_default(messages):
    if len(messages) == 1:
        return message(tool_use("c-delegate", "delegate", PLAN), stop_reason="tool_use")
    return message(text("Informe: el trabajo se reparte [F1] y el paralelismo reduce la latencia [F2]."))


class World:
    """Encamina cada petición al guion del coordinador o del subagente que la hace."""

    def __init__(self, coordinator: Behavior = coordinator_default, subagents: dict[str, Behavior] | None = None):
        self.coordinator = coordinator
        self.subagents = subagents or {
            "COORDINACION": researcher("https://a.org/coord", "Los coordinadores reparten el trabajo entre subagentes"),
            "PARALELISMO": researcher("https://b.org/par", "La ejecución en paralelo reduce la latencia total"),
        }
        self.client = FakeClient(self)

    def __call__(self, params: dict[str, Any]) -> Any:
        system = params["system"][0]["text"]
        messages = params["messages"]
        if system.startswith("Eres el coordinador"):
            return self.coordinator(messages)
        brief = messages[0]["content"]
        for key, behavior in self.subagents.items():
            if key in brief:
                result = behavior(messages)
                if isinstance(result, BaseException):
                    raise result
                return result
        raise AssertionError(f"subagente sin guion: {brief!r}")

    def requests_of(self, who: str) -> list[dict[str, Any]]:
        if who == "coordinator":
            return [r for r in self.client.requests if r["system"][0]["text"].startswith("Eres el coordinador")]
        return [r for r in self.client.requests if who in str(r["messages"][0]["content"])]


def make_coordinator(world: World, max_delegations: int = 1) -> tuple[Coordinator, Tracer]:
    tracer = Tracer()
    coordinator = Coordinator(
        client=world.client,
        settings=CoordinatorSettings(
            model="claude-opus-5-5", effort="high", limits=BudgetLimits(max_iterations=8), max_delegations=max_delegations
        ),
        subagent_settings=SubagentSettings(
            model="claude-opus-5-5", effort="low", limits=BudgetLimits(max_iterations=6, max_tool_calls=10)
        ),
        tracer=tracer,
        fetcher=fake_fetch,
    )
    return coordinator, tracer


async def test_end_to_end_report_with_validated_findings():
    world = World()
    coordinator, _ = make_coordinator(world)
    report = await coordinator.run(QUESTION)

    assert report.stop is StopReason.DONE
    assert "[F1]" in report.text and "[F2]" in report.text
    assert [r.task_id for r in report.subagent_results] == ["T1", "T2"]
    assert [(f.id, f.task_id, f.url) for f in report.findings] == [
        ("F1", "T1", "https://a.org/coord"),
        ("F2", "T2", "https://b.org/par"),
    ]
    assert [e.id for e in report.evidence] == ["E1", "E2"]
    assert len(report.plans) == 1
    total = report.total_usage
    assert total.input_tokens == sum(
        u.input_tokens for u in [report.coordinator_usage, *(r.usage for r in report.subagent_results)]
    )


async def test_subagent_starts_with_only_its_brief_and_its_tools():
    world = World()
    coordinator, _ = make_coordinator(world)
    await coordinator.run(QUESTION)

    for key in ("COORDINACION", "PARALELISMO"):
        first = world.requests_of(key)[0]
        assert len(first["messages"]) == 1, "el historial del subagente empieza solo con su encargo"
        brief = first["messages"][0]["content"]
        assert "PREGUNTA-ORIGINAL" not in brief, "el subagente no ve la pregunta original"
        other = "PARALELISMO" if key == "COORDINACION" else "COORDINACION"
        assert other not in brief, "el subagente no ve otras tareas"
        assert first["system"][0]["text"].startswith("Eres un subagente")
        assert sorted(t["name"] for t in first["tools"]) == ["fetch_url", "submit_findings"]


async def test_coordinator_sees_only_validated_findings_not_raw_pages():
    world = World()
    coordinator, _ = make_coordinator(world)
    await coordinator.run(QUESTION)

    coordinator_requests = world.requests_of("coordinator")
    assert [t["name"] for t in coordinator_requests[0]["tools"]] == ["delegate"]
    after_delegate = coordinator_requests[1]["messages"][-1]["content"][0]
    assert after_delegate["tool_use_id"] == "c-delegate"
    payload = json.loads(after_delegate["content"])
    assert [r["task_id"] for r in payload] == ["T1", "T2"]
    assert payload[0]["findings"][0]["id"] == "F1"
    serialized = json.dumps(coordinator_requests[1]["messages"], default=str)
    assert "SECRETO-PAGINA" not in serialized, "el texto bruto de las páginas no llega al coordinador"
    assert "s-fetch" not in serialized, "el historial de herramientas del subagente no llega al coordinador"


async def test_subagent_cannot_cite_evidence_of_another_subagent():
    world = World(
        subagents={
            "COORDINACION": researcher("https://a.org/coord", "Los coordinadores reparten el trabajo entre subagentes"),
            # T2 lee su página pero cita E1, que descargó T1.
            "PARALELISMO": researcher(
                "https://b.org/par", "Los coordinadores reparten el trabajo entre subagentes", cite="E1"
            ),
        }
    )
    coordinator, _ = make_coordinator(world)
    report = await coordinator.run(QUESTION)

    t1, t2 = report.subagent_results
    assert len(t1.findings) == 1
    assert t2.findings == [] and "no es de esta tarea" in t2.discarded[0].reason


async def test_rejected_quote_is_returned_so_the_subagent_can_fix_it():
    good = "Los coordinadores reparten el trabajo entre subagentes"

    def fixer(messages):
        n = len(messages)
        if n == 1:
            return message(tool_use("f1", "fetch_url", {"url": "https://a.org/coord"}), stop_reason="tool_use")
        if n == 3:
            bad = {"claim": "x", "evidence_id": evidence_id_in(messages), "quote": "una cita que no está en la página", "confidence": "low"}
            return message(tool_use("f2", "submit_findings", {"findings": [bad]}), stop_reason="tool_use")
        if n == 5:
            feedback = messages[-1]["content"][0]["content"]
            assert "no aparece literalmente" in feedback
            fixed = {"claim": "Reparten el trabajo.", "evidence_id": "E1", "quote": good, "confidence": "high"}
            return message(tool_use("f3", "submit_findings", {"findings": [fixed]}), stop_reason="tool_use")
        return message(text("Listo."))

    world = World(subagents={"COORDINACION": fixer, "PARALELISMO": researcher("https://b.org/par", "La ejecución en paralelo reduce la latencia total")})
    coordinator, _ = make_coordinator(world)
    report = await coordinator.run(QUESTION)

    t1 = report.subagent_results[0]
    assert [f.claim for f in t1.findings] == ["Reparten el trabajo."]
    assert len(t1.discarded) == 1


async def test_invalid_plan_is_returned_to_coordinator_and_no_subagent_runs():
    bad_plan = {**PLAN, "tasks": PLAN["tasks"][:1]}  # una sola tarea y A2 sin cubrir

    def coordinator(messages):
        n = len(messages)
        if n == 1:
            return message(tool_use("c1", "delegate", bad_plan), stop_reason="tool_use")
        if n == 3:
            error = messages[-1]["content"][0]
            assert error["is_error"] is True and "Plan inválido" in error["content"]
            return message(tool_use("c2", "delegate", PLAN), stop_reason="tool_use")
        return message(text("Informe [F1] [F2]."))

    world = World(coordinator=coordinator)
    coordinator_, _ = make_coordinator(world)
    report = await coordinator_.run(QUESTION)

    assert len(report.plans) == 1
    assert len(world.requests_of("COORDINACION")) == 3, "T1 se ejecutó una sola vez, con el plan válido"
    assert len(report.findings) == 2


async def test_max_delegations_is_enforced_by_the_app():
    def coordinator(messages):
        n = len(messages)
        if n in (1, 3):
            return message(tool_use(f"c{n}", "delegate", PLAN), stop_reason="tool_use")
        error = messages[-1]["content"][0]
        assert error["is_error"] is True and "máximo 1" in error["content"]
        return message(text("Informe [F1]."))

    world = World(coordinator=coordinator)
    coordinator_, _ = make_coordinator(world, max_delegations=1)
    report = await coordinator_.run(QUESTION)

    assert len(report.plans) == 1 and len(report.subagent_results) == 2


async def test_failing_subagent_does_not_stop_the_others():
    world = World(
        subagents={
            "COORDINACION": lambda messages: RuntimeError("caída del subagente"),
            "PARALELISMO": researcher("https://b.org/par", "La ejecución en paralelo reduce la latencia total"),
        }
    )
    coordinator, _ = make_coordinator(world)
    report = await coordinator.run(QUESTION)

    t1, t2 = report.subagent_results
    assert t1.stop is StopReason.ERROR and "caída del subagente" in t1.error
    assert t2.stop is StopReason.DONE and len(t2.findings) == 1
    payload = json.loads(world.requests_of("coordinator")[1]["messages"][-1]["content"][0]["content"])
    assert payload[0]["stop"] == "error" and "error" in payload[0]


async def test_each_subagent_has_its_own_budget():
    def endless(messages):
        return message(tool_use(f"e{len(messages)}", "fetch_url", {"url": "https://a.org/coord"}), stop_reason="tool_use")

    world = World(subagents={"COORDINACION": endless, "PARALELISMO": researcher("https://b.org/par", "La ejecución en paralelo reduce la latencia total")})
    coordinator, _ = make_coordinator(world)
    report = await coordinator.run(QUESTION)

    t1, t2 = report.subagent_results
    assert t1.stop is StopReason.MAX_ITERATIONS and t1.iterations == 6
    assert t2.stop is StopReason.DONE, "el agotamiento de T1 no consume el presupuesto de T2"


async def test_trace_forms_a_tree_coordinator_to_subagents():
    world = World()
    coordinator, tracer = make_coordinator(world)
    await coordinator.run(QUESTION)

    coord_span = next(e.span_id for e in tracer.events if e.agent == "coordinator")
    sub_events = [e for e in tracer.events if e.agent.startswith("subagent:")]
    assert {e.agent for e in sub_events} == {"subagent:T1", "subagent:T2"}
    assert {e.parent_span_id for e in sub_events} == {coord_span}
    assert len({e.span_id for e in sub_events}) == 2, "cada subagente tiene su propio span"
    types = {e.type for e in tracer.events}
    assert {"plan", "delegate_result", "evidence", "finding_accepted", "subagent_result"} <= types
