"""Executor: cómo se ejecutan las tareas de los subagentes.

Fase 2: SequentialExecutor. La fase 3 añade ParallelExecutor con la misma
interfaz para compararlos en el benchmark.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Protocol

from ..core.types import StopReason

if TYPE_CHECKING:  # evita el ciclo agents.coordinator -> execution -> agents
    from ..agents.contracts import SubagentResult, TaskSpec

RunOne = Callable[["TaskSpec"], Awaitable["SubagentResult"]]


class Executor(Protocol):
    async def run(self, tasks: Sequence[TaskSpec], run_one: RunOne) -> list[SubagentResult]: ...


async def run_isolated(task: TaskSpec, run_one: RunOne) -> SubagentResult:
    """Un fallo de un subagente se convierte en resultado de error; no afecta a los demás."""
    from ..agents.contracts import SubagentResult

    try:
        return await run_one(task)
    except Exception as exc:  # noqa: BLE001 - aislamiento de fallos entre subagentes
        return SubagentResult(task_id=task.id, stop=StopReason.ERROR, error=f"{type(exc).__name__}: {exc}")


class SequentialExecutor:
    async def run(self, tasks: Sequence[TaskSpec], run_one: RunOne) -> list[SubagentResult]:
        return [await run_isolated(task, run_one) for task in tasks]
