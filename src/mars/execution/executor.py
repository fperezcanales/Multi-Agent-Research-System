"""Executor: cómo se ejecutan las tareas de los subagentes.

Dos estrategias con la misma interfaz, intercambiables por configuración:
- SequentialExecutor: una tarea tras otra.
- ParallelExecutor: concurrencia limitada por un semáforo.

En ambas, cada tarea está aislada (un fallo o un timeout se convierte en un
resultado de error), registra su duración y los resultados se devuelven en el
orden del plan, no en el de llegada, para que la síntesis no dependa del modo.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Protocol

from ..core.types import StopReason

if TYPE_CHECKING:  # evita el ciclo agents.coordinator -> execution -> agents
    from ..agents.contracts import SubagentResult, TaskSpec

RunOne = Callable[["TaskSpec"], Awaitable["SubagentResult"]]


class Executor(Protocol):
    mode: str

    async def run(self, tasks: Sequence[TaskSpec], run_one: RunOne) -> list[SubagentResult]: ...


async def run_isolated(task: TaskSpec, run_one: RunOne, timeout: float | None = None) -> SubagentResult:
    """Ejecuta una tarea aislada: fallo o timeout se convierten en resultado, nunca en excepción."""
    from ..agents.contracts import SubagentResult

    started = time.monotonic()
    try:
        if timeout is None:
            result = await run_one(task)
        else:
            result = await asyncio.wait_for(run_one(task), timeout=timeout)
    except TimeoutError:
        result = SubagentResult(task_id=task.id, stop=StopReason.TIMEOUT, error=f"superó {timeout:.0f} s")
    except Exception as exc:  # noqa: BLE001 - aislamiento de fallos entre subagentes
        result = SubagentResult(task_id=task.id, stop=StopReason.ERROR, error=f"{type(exc).__name__}: {exc}")
    result.started_at = started
    result.elapsed_s = time.monotonic() - started
    return result


class SequentialExecutor:
    mode = "sequential"

    def __init__(self, task_timeout: float | None = None) -> None:
        self.task_timeout = task_timeout

    async def run(self, tasks: Sequence[TaskSpec], run_one: RunOne) -> list[SubagentResult]:
        return [await run_isolated(task, run_one, self.task_timeout) for task in tasks]


class ParallelExecutor:
    mode = "parallel"

    def __init__(self, max_concurrency: int = 4, task_timeout: float | None = None) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency debe ser al menos 1")
        self.max_concurrency = max_concurrency
        self.task_timeout = task_timeout

    async def run(self, tasks: Sequence[TaskSpec], run_one: RunOne) -> list[SubagentResult]:
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def guarded(task: TaskSpec) -> SubagentResult:
            async with semaphore:
                # El timeout cuenta desde que la tarea obtiene su turno, no desde que espera.
                return await run_isolated(task, run_one, self.task_timeout)

        # gather conserva el orden de entrada: los resultados salen en el orden del plan.
        return list(await asyncio.gather(*(guarded(t) for t in tasks)))


def make_executor(mode: str, max_concurrency: int = 4, task_timeout: float | None = None) -> Executor:
    if mode == "sequential":
        return SequentialExecutor(task_timeout)
    if mode == "parallel":
        return ParallelExecutor(max_concurrency, task_timeout)
    raise ValueError(f"modo de ejecución desconocido: {mode!r} (sequential | parallel)")
