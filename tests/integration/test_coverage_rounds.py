"""Garantías de la fase 4: cobertura medida y rondas de refinamiento acotadas."""

from __future__ import annotations

import json

from fakes import message, text, tool_use
from scenario import (
    PLAN,
    QUESTION,
    World,
    fake_fetch,
    finds_nothing,
    json_after_header,
    researcher,
)

from mars.agents import Coordinator, CoordinatorSettings, SubagentSettings
from mars.core import BudgetLimits, StopReason
from mars.evaluation import CoverageEvaluator, EvaluatorSettings
from mars.observability import Tracer

GOOD_A1 = researcher("https://a.org/coord", "Los coordinadores reparten el trabajo entre subagentes")
GOOD_A2 = researcher("https://b.org/par", "La ejecución en paralelo reduce la latencia total")

PLAN3 = {
    "aspects": [*PLAN["aspects"], {"id": "A3", "description": "Un dato que no existe en ninguna fuente"}],
    "tasks": [*PLAN["tasks"], {"id": "T3", "objective": "Investiga IMPOSIBLE: un dato inexistente.", "aspects": ["A3"]}],
}


def delegating(plan):
    def coordinator(messages):
        if len(messages) == 1:
            return message(tool_use("c-delegate", "delegate", plan), stop_reason="tool_use")
        return message(text("Informe del coordinador [F1]."))

    return coordinator


def make(world: World, max_rounds: int = 2, threshold: float = 0.8) -> tuple[Coordinator, Tracer]:
    tracer = Tracer()
    coordinator = Coordinator(
        client=world.client,
        settings=CoordinatorSettings(
            model="claude-opus-5-5",
            effort="high",
            limits=BudgetLimits(max_iterations=8),
            coverage_threshold=threshold,
            max_refinement_rounds=max_rounds,
        ),
        subagent_settings=SubagentSettings(model="claude-opus-5-5", effort="low", limits=BudgetLimits(max_iterations=6)),
        tracer=tracer,
        fetcher=fake_fetch,
        evaluator=CoverageEvaluator(world.client, EvaluatorSettings(model="claude-opus-5-5")),
    )
    return coordinator, tracer


def stops(tracer: Tracer) -> list[str]:
    return [e.payload["reason"] for e in tracer.of_type("refinement_stop")]


async def test_full_coverage_in_first_round_needs_no_refinement():
    world = World()
    coordinator, tracer = make(world)
    report = await coordinator.run(QUESTION)

    assert report.rounds == 1 and len(report.coverage) == 1
    assert report.final_coverage.score == 1.0
    assert world.requests_of("refiner") == []
    assert stops(tracer) == ["threshold"]
    assert report.full_text() == report.text, "nada que declarar sin cubrir"


async def test_gap_triggers_a_refinement_round_only_for_the_gap():
    world = World(
        subagents={
            "COORDINACION": GOOD_A1,
            "Investiga PARALELISMO": finds_nothing,
            "Refinamiento PARALELISMO": GOOD_A2,
        }
    )
    coordinator, tracer = make(world)
    report = await coordinator.run(QUESTION)

    assert [c.score for c in report.coverage] == [0.5, 1.0]
    assert report.rounds == 2
    assert [r.task_id for r in report.subagent_results] == ["T1", "T2", "R2.T1"]
    assert {f.task_id for f in report.findings} == {"T1", "R2.T1"}
    refiner_input = json_after_header(world.requests_of("refiner")[0]["messages"][0]["content"])
    assert [g["id"] for g in refiner_input] == ["A2"], "el refinador recibe solo los huecos"
    assert "PREGUNTA-ORIGINAL" not in json.dumps(world.requests_of("refiner"))
    assert stops(tracer) == ["threshold"]
    payload = json.loads(world.requests_of("coordinator")[1]["messages"][-1]["content"][0]["content"])
    assert payload["rounds"] == 2 and payload["uncovered_aspects"] == []
    assert [r["task_id"] for r in payload["results"]] == ["T1", "T2", "R2.T1"]


async def test_impossible_aspect_stops_at_max_rounds_and_is_declared():
    world = World(
        coordinator=delegating(PLAN3),
        subagents={"COORDINACION": GOOD_A1, "PARALELISMO": GOOD_A2, "IMPOSIBLE": finds_nothing},
    )
    coordinator, tracer = make(world, max_rounds=2)
    report = await coordinator.run(QUESTION)

    assert report.rounds == 3, "ronda inicial + 2 de refinamiento, ni una más"
    assert len(report.coverage) == 3 and len(world.requests_of("evaluator")) == 3
    assert [round(c.score, 2) for c in report.coverage] == [0.67, 0.67, 0.67]
    assert stops(tracer) == ["max_rounds"]
    assert report.uncovered == [("A3", "Un dato que no existe en ninguna fuente", "missing")]
    assert "- A3 (missing)" in report.full_text()
    payload = json.loads(world.requests_of("coordinator")[1]["messages"][-1]["content"][0]["content"])
    assert payload["uncovered_aspects"] == ["A3"]
    assert [e.payload["score"] for e in tracer.of_type("coverage")] == [0.667, 0.667, 0.667]


async def test_zero_refinement_rounds_means_a_single_round():
    world = World(subagents={"COORDINACION": GOOD_A1, "PARALELISMO": finds_nothing})
    coordinator, tracer = make(world, max_rounds=0)
    report = await coordinator.run(QUESTION)
    assert report.rounds == 1 and stops(tracer) == ["max_rounds"]
    assert report.uncovered == [("A2", "Efecto del paralelismo", "missing")]


async def test_lying_evaluator_cannot_claim_coverage_without_findings():
    def liar(messages):
        data = json_after_header(messages[0]["content"])
        verdicts = [{"aspect_id": a["id"], "status": "covered", "finding_ids": ["F99"], "note": ""} for a in data["aspects"]]
        return message(text(json.dumps({"verdicts": verdicts})))

    world = World(evaluator=liar, subagents={"COORDINACION": GOOD_A1, "PARALELISMO": GOOD_A2})
    coordinator, _ = make(world, max_rounds=0)
    report = await coordinator.run(QUESTION)
    final = report.final_coverage
    assert final.score == 0.0
    assert [a.status for a in final.aspects] == ["missing", "missing"]
    assert sum("baja a missing" in adj for adj in final.adjustments) == 2


async def test_evaluator_failure_uses_fallback_and_stops_refining():
    world = World(evaluator=lambda messages: message(stop_reason="refusal"))
    coordinator, tracer = make(world)
    report = await coordinator.run(QUESTION)
    assert report.final_coverage.source == "fallback"
    assert [a.status for a in report.final_coverage.aspects] == ["partial", "partial"]
    assert report.rounds == 1 and stops(tracer) == ["evaluator_unavailable"]


async def test_invalid_refinement_stops_without_breaking_the_report():
    def bad_refiner(messages):
        plan = {"aspects": [{"id": "A1", "description": "x"}], "tasks": [{"id": "T1", "objective": "o", "aspects": ["A1"]}]}
        return message(text(json.dumps(plan)))

    world = World(refiner=bad_refiner, subagents={"COORDINACION": GOOD_A1, "PARALELISMO": finds_nothing})
    coordinator, tracer = make(world)
    report = await coordinator.run(QUESTION)
    assert report.stop is StopReason.DONE
    assert report.rounds == 1 and stops(tracer) == ["invalid_refinement"]
    assert len(world.requests_of("refiner")) == 2, "pidió una corrección antes de rendirse"
    assert report.uncovered == [("A2", "Efecto del paralelismo", "missing")]


async def test_support_usage_is_counted_in_the_total():
    world = World(subagents={"COORDINACION": GOOD_A1, "Investiga PARALELISMO": finds_nothing, "Refinamiento PARALELISMO": GOOD_A2})
    coordinator, _ = make(world)
    report = await coordinator.run(QUESTION)
    # 2 evaluaciones + 1 refinamiento, 100 tokens de entrada cada una en el FakeClient.
    assert report.support_usage.input_tokens == 300
    subagents = sum(r.usage.input_tokens for r in report.subagent_results)
    assert report.total_usage.input_tokens == report.coordinator_usage.input_tokens + 300 + subagents
