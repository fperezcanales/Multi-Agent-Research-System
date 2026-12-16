import asyncio

import pytest

from mars.agents import SubagentResult, TaskSpec
from mars.core import StopReason
from mars.execution import ParallelExecutor, SequentialExecutor, make_executor


def task(i):
    return TaskSpec(id=f"T{i}", objective="x", aspects=["A1"])


class Probe:
    """run_one instrumentado: mide concurrencia y orden de finalización."""

    def __init__(self, delays: dict[str, float] | None = None, fail: set[str] = frozenset()) -> None:
        self.delays = delays or {}
        self.fail = fail
        self.active = 0
        self.peak = 0
        self.finished: list[str] = []

    async def __call__(self, t: TaskSpec) -> SubagentResult:
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delays.get(t.id, 0.05))
            if t.id in self.fail:
                raise RuntimeError("subagente roto")
            return SubagentResult(task_id=t.id, stop=StopReason.DONE)
        finally:
            self.active -= 1
            self.finished.append(t.id)


async def test_sequential_keeps_task_order_and_isolates_failures():
    probe = Probe(fail={"T2"})
    results = await SequentialExecutor().run([task(1), task(2), task(3)], probe)
    assert probe.peak == 1
    assert [(r.task_id, r.stop) for r in results] == [
        ("T1", StopReason.DONE),
        ("T2", StopReason.ERROR),
        ("T3", StopReason.DONE),
    ]
    assert results[1].error == "RuntimeError: subagente roto"
    assert results[1].for_coordinator()["error"] == "RuntimeError: subagente roto"


async def test_parallel_respects_max_concurrency():
    probe = Probe()
    loop = asyncio.get_running_loop()
    started = loop.time()
    await ParallelExecutor(max_concurrency=2).run([task(i) for i in range(1, 5)], probe)
    elapsed = loop.time() - started
    assert probe.peak == 2
    assert 0.09 <= elapsed < 0.2, "4 tareas de 0,05 s con concurrencia 2 duran unos 0,1 s"


async def test_parallel_returns_results_in_plan_order_not_completion_order():
    probe = Probe(delays={"T1": 0.15, "T2": 0.01, "T3": 0.05})
    results = await ParallelExecutor(max_concurrency=3).run([task(1), task(2), task(3)], probe)
    assert probe.finished == ["T2", "T3", "T1"]
    assert [r.task_id for r in results] == ["T1", "T2", "T3"]


async def test_parallel_isolates_failures():
    probe = Probe(fail={"T2"})
    results = await ParallelExecutor(max_concurrency=3).run([task(1), task(2), task(3)], probe)
    assert [r.stop for r in results] == [StopReason.DONE, StopReason.ERROR, StopReason.DONE]


@pytest.mark.parametrize("executor", [SequentialExecutor(task_timeout=0.05), ParallelExecutor(2, task_timeout=0.05)])
async def test_task_timeout_becomes_result(executor):
    probe = Probe(delays={"T1": 1.0, "T2": 0.01})
    results = await executor.run([task(1), task(2)], probe)
    assert results[0].stop is StopReason.TIMEOUT and "superó" in results[0].error
    assert results[1].stop is StopReason.DONE


async def test_elapsed_time_is_recorded_per_task():
    probe = Probe(delays={"T1": 0.05, "T2": 0.1})
    results = await ParallelExecutor(2).run([task(1), task(2)], probe)
    assert 0.04 <= results[0].elapsed_s < 0.09
    assert 0.09 <= results[1].elapsed_s < 0.15


async def test_both_modes_produce_the_same_results():
    tasks = [task(i) for i in range(1, 5)]
    seq = await SequentialExecutor().run(tasks, Probe())
    par = await ParallelExecutor(4).run(tasks, Probe())
    assert [(r.task_id, r.stop) for r in seq] == [(r.task_id, r.stop) for r in par]


def test_make_executor():
    assert make_executor("sequential").mode == "sequential"
    par = make_executor("parallel", max_concurrency=3, task_timeout=10)
    assert (par.mode, par.max_concurrency, par.task_timeout) == ("parallel", 3, 10)
    with pytest.raises(ValueError):
        make_executor("distribuido")
    with pytest.raises(ValueError):
        ParallelExecutor(max_concurrency=0)
