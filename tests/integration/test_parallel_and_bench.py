"""Garantías de la fase 3 con modelo simulado y latencia artificial."""

from __future__ import annotations

import json

import pytest
from fakes import message, text
from scenario import PLAN, QUESTION, World, fake_fetch

from mars.agents import Coordinator, CoordinatorSettings, PlanError, ResearchPlan, SubagentSettings
from mars.core import BudgetLimits, StopReason
from mars.execution import ParallelExecutor, SequentialExecutor
from mars.execution.benchmark import Question, run_benchmark
from mars.observability import Tracer

LATENCY = 0.05  # por llamada al modelo; cada subagente hace 3 llamadas


def make(world: World, executor=None) -> Coordinator:
    return Coordinator(
        client=world.client,
        settings=CoordinatorSettings(model="claude-opus-5-5", effort="high", limits=BudgetLimits(max_iterations=8)),
        subagent_settings=SubagentSettings(model="claude-opus-5-5", effort="low", limits=BudgetLimits(max_iterations=6)),
        tracer=Tracer(),
        executor=executor,
        fetcher=fake_fetch,
    )


async def test_parallel_is_faster_and_gives_the_same_result():
    world = World(delay=LATENCY)
    coordinator = make(world)
    plan = ResearchPlan.model_validate(PLAN)

    seq = await coordinator.run_plan(plan, SequentialExecutor())
    par = await coordinator.run_plan(plan, ParallelExecutor(4))

    assert seq.mode == "sequential" and par.mode == "parallel"
    assert seq.wall_s >= 2 * 3 * LATENCY * 0.9
    assert par.wall_s < seq.wall_s * 0.7, "dos subagentes en paralelo tardan como uno"
    assert [r.task_id for r in seq.results] == [r.task_id for r in par.results] == ["T1", "T2"]
    assert {f.url for f in seq.findings} == {f.url for f in par.findings}
    assert seq.usage.input_tokens == par.usage.input_tokens


async def test_full_flow_with_parallel_executor():
    world = World(delay=0.01)
    report = await make(world, ParallelExecutor(4)).run(QUESTION)
    assert report.stop is StopReason.DONE
    assert sorted(f.task_id for f in report.findings) == ["T1", "T2"]


async def test_run_plan_rejects_invalid_plans():
    coordinator = make(World())
    bad = ResearchPlan.model_validate({**PLAN, "tasks": PLAN["tasks"][:1]})
    with pytest.raises(PlanError):
        await coordinator.run_plan(bad, SequentialExecutor())


async def test_propose_plan_uses_structured_output_without_tools():
    world = World()
    plan, usage = await make(world).propose_plan(QUESTION)
    assert [t.id for t in plan.tasks] == ["T1", "T2"]
    request = world.requests_of("planner")[0]
    assert "tools" not in request
    fmt = request["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["additionalProperties"] is False
    assert usage.input_tokens == 100


async def test_propose_plan_asks_for_correction_once():
    bad = {**PLAN, "tasks": PLAN["tasks"][:1]}
    replies = iter([message(text(json.dumps(bad))), message(text(json.dumps(PLAN)))])
    world = World(planner=lambda messages: next(replies))
    plan, usage = await make(world).propose_plan(QUESTION)
    assert len(plan.tasks) == 2
    retry = world.requests_of("planner")[1]["messages"]
    assert "Plan inválido" in retry[-1]["content"] and len(retry) == 3
    assert usage.input_tokens == 200


async def test_propose_plan_gives_up_after_max_attempts():
    world = World(planner=lambda messages: message(text('{"aspects": [], "tasks": []}')))
    with pytest.raises(PlanError, match="2 intentos"):
        await make(world).propose_plan(QUESTION, max_attempts=2)


async def test_benchmark_reuses_cached_plans_and_alternates_mode_order(tmp_path):
    world = World(delay=0.02)
    coordinator = make(world)
    questions = [Question("q01", QUESTION), Question("q02", QUESTION + " (bis)")]
    executors = [SequentialExecutor(), ParallelExecutor(4)]

    report = await run_benchmark(coordinator, questions, executors, plans_dir=tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["q01.json", "q02.json"]
    assert [r.mode_order for r in report.results] == [["sequential", "parallel"], ["parallel", "sequential"]]
    for r in report.results:
        assert r.comparison.same_aspects and r.comparison.url_jaccard == 1.0
        assert r.comparison.speedup > 1.3
        assert r.modes["sequential"].aspects_covered == ["A1", "A2"]
    summary = report.summary()
    assert summary["questions"] == 2 and summary["same_aspects_rate"] == 1.0

    planner_calls = len(world.requests_of("planner"))
    await run_benchmark(coordinator, questions, executors, plans_dir=tmp_path)
    assert len(world.requests_of("planner")) == planner_calls, "la segunda ejecución reutiliza los planes guardados"
