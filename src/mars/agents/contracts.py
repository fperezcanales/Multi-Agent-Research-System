"""Contratos tipados entre coordinador, aplicación y subagentes.

Lo que produce un LLM (plan, hallazgos) entra por estos modelos y la
aplicación lo valida antes de usarlo. Lo que solo puede crear la aplicación
(Evidence, ids de hallazgos, SubagentResult) no tiene herramienta asociada.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import Field

from ..core.tools import ToolInput
from ..core.types import StopReason, UsageTotals

# --- Producido por el coordinador (entrada de la herramienta delegate) ---


class Aspect(ToolInput):
    id: str = Field(description="Identificador corto del aspecto, p. ej. 'A1'.")
    description: str = Field(description="Qué debe cubrir la respuesta sobre este aspecto.")


class TaskSpec(ToolInput):
    id: str = Field(description="Identificador corto de la tarea, p. ej. 'T1'.")
    objective: str = Field(description="Encargo autocontenido para el subagente: qué investigar y por qué.")
    aspects: list[str] = Field(description="Ids de los aspectos del plan que cubre esta tarea.")


class ResearchPlan(ToolInput):
    aspects: list[Aspect] = Field(description="Aspectos que la respuesta final debe cubrir.")
    tasks: list[TaskSpec] = Field(description="Subtareas independientes, una por subagente.")


class PlanError(ValueError):
    """Plan inválido. El mensaje vuelve al coordinador para que replanifique."""


def validate_plan(plan: ResearchPlan, *, min_tasks: int, max_tasks: int) -> None:
    problems: list[str] = []
    aspect_ids = [a.id for a in plan.aspects]
    task_ids = [t.id for t in plan.tasks]
    if not plan.aspects:
        problems.append("el plan no tiene aspectos")
    if len(set(aspect_ids)) != len(aspect_ids):
        problems.append("hay ids de aspecto repetidos")
    if not min_tasks <= len(plan.tasks) <= max_tasks:
        problems.append(f"el plan debe tener entre {min_tasks} y {max_tasks} tareas (tiene {len(plan.tasks)})")
    if len(set(task_ids)) != len(task_ids):
        problems.append("hay ids de tarea repetidos")
    known = set(aspect_ids)
    for task in plan.tasks:
        if not task.objective.strip():
            problems.append(f"la tarea {task.id} no tiene objetivo")
        if not task.aspects:
            problems.append(f"la tarea {task.id} no cubre ningún aspecto")
        unknown = [a for a in task.aspects if a not in known]
        if unknown:
            problems.append(f"la tarea {task.id} cita aspectos inexistentes: {unknown}")
    covered = {a for t in plan.tasks for a in t.aspects}
    uncovered = [a for a in aspect_ids if a not in covered]
    if uncovered:
        problems.append(f"aspectos sin ninguna tarea: {uncovered}")
    if problems:
        raise PlanError("Plan inválido: " + "; ".join(problems) + ".")


def validate_refinement(plan: ResearchPlan, gaps: list[str], *, max_tasks: int) -> None:
    """Un plan de refinamiento solo puede atacar los huecos y debe cubrirlos todos."""
    validate_plan(plan, min_tasks=1, max_tasks=max_tasks)
    problems: list[str] = []
    listed = [a.id for a in plan.aspects]
    if sorted(listed) != sorted(gaps):
        problems.append(f"los aspectos del refinamiento deben ser exactamente los huecos {gaps} (son {listed})")
    for task in plan.tasks:
        outside = [a for a in task.aspects if a not in gaps]
        if outside:
            problems.append(f"la tarea {task.id} cubre aspectos que no son huecos: {outside}")
    if problems:
        raise PlanError("Refinamiento inválido: " + "; ".join(problems) + ".")


def renumber_tasks(plan: ResearchPlan, round_: int) -> ResearchPlan:
    """Ids únicos entre rondas: la tarea T1 de la ronda 2 pasa a R2.T1."""
    return plan.model_copy(
        update={"tasks": [t.model_copy(update={"id": f"R{round_}.{t.id}"}) for t in plan.tasks]}
    )


# --- Producido por el subagente (entrada de la herramienta submit_findings) ---


class FindingInput(ToolInput):
    claim: str = Field(description="Afirmación concreta que responde a parte del encargo.")
    evidence_id: str = Field(description="Id de la evidencia que la respalda, tal como lo dio fetch_url (p. ej. 'E3').")
    quote: str = Field(description="Fragmento copiado literalmente del texto de esa evidencia que respalda la afirmación.")
    confidence: Literal["low", "medium", "high"] = Field(description="Confianza en la afirmación.")


class SubmitFindingsInput(ToolInput):
    findings: list[FindingInput] = Field(description="Hallazgos a entregar.")


# --- Creado solo por la aplicación ---


@dataclass(frozen=True)
class Evidence:
    id: str
    owner: str  # id de la tarea cuyo subagente la descargó
    url: str
    text: str
    content_hash: str
    fetched_at: float


@dataclass(frozen=True)
class Finding:
    id: str
    task_id: str
    claim: str
    evidence_id: str
    url: str
    quote: str
    confidence: str
    # Hallazgo calculado por la aplicación sobre evidencia de datos: la operación
    # (ComputeInput serializado) que lo reproduce. quote es su descripción canónica.
    computation: dict | None = None

    @property
    def kind(self) -> str:
        return "computed" if self.computation is not None else "quote"


@dataclass(frozen=True)
class DiscardedFinding:
    task_id: str
    claim: str
    reason: str


@dataclass
class SubagentResult:
    task_id: str
    stop: StopReason
    findings: list[Finding] = field(default_factory=list)
    discarded: list[DiscardedFinding] = field(default_factory=list)
    usage: UsageTotals = field(default_factory=UsageTotals)
    iterations: int = 0
    tool_calls: int = 0
    error: str | None = None
    started_at: float = 0.0  # reloj monotónico; lo rellena el Executor
    elapsed_s: float = 0.0

    def for_coordinator(self) -> dict:
        """Lo único que ve el coordinador de un subagente: hallazgos validados, no su historial."""
        return {
            "task_id": self.task_id,
            "stop": self.stop.value,
            **({"error": self.error} if self.error else {}),
            "findings": [
                {
                    "id": f.id,
                    "claim": f.claim,
                    "quote": f.quote,
                    "url": f.url,
                    "confidence": f.confidence,
                    **({"kind": "computed"} if f.computation is not None else {}),
                }
                for f in self.findings
            ],
            "discarded": len(self.discarded),
        }
