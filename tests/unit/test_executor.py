from mars.agents import SubagentResult, TaskSpec
from mars.core import StopReason
from mars.execution import SequentialExecutor


def task(i):
    return TaskSpec(id=f"T{i}", objective="x", aspects=["A1"])


async def test_sequential_keeps_task_order_and_isolates_failures():
    order: list[str] = []

    async def run_one(t: TaskSpec) -> SubagentResult:
        order.append(t.id)
        if t.id == "T2":
            raise RuntimeError("subagente roto")
        return SubagentResult(task_id=t.id, stop=StopReason.DONE)

    results = await SequentialExecutor().run([task(1), task(2), task(3)], run_one)
    assert order == ["T1", "T2", "T3"]
    assert [(r.task_id, r.stop) for r in results] == [
        ("T1", StopReason.DONE),
        ("T2", StopReason.ERROR),
        ("T3", StopReason.DONE),
    ]
    assert results[1].error == "RuntimeError: subagente roto"
    assert results[1].for_coordinator()["error"] == "RuntimeError: subagente roto"
