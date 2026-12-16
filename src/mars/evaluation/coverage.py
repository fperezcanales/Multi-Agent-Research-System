"""Evaluación de cobertura (fase 4).

El LLM juzga, aspecto por aspecto, si los hallazgos lo cubren. La aplicación
sanea ese juicio y calcula el número:

- un aspecto sin veredicto cuenta como missing;
- los finding_ids que no existen se descartan;
- un covered o partial sin ningún hallazgo válido baja a missing;
- coverage = (covered + 0,5 x partial) / total.

Si el juez falla (rechazo, error o salida inválida), la aplicación usa una
regla determinista de respaldo y lo deja registrado.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, ValidationError

from ..core import AgentConfig, AgentRunner, Budget, BudgetLimits, StopReason, ToolInput, ToolRegistry, UsageTotals
from ..core.tools import strict_schema
from ..observability import Span

if TYPE_CHECKING:  # evita el ciclo agents.coordinator -> evaluation -> agents
    from ..agents.contracts import Aspect, Finding, ResearchPlan

Status = Literal["covered", "partial", "missing"]
WEIGHTS: dict[str, float] = {"covered": 1.0, "partial": 0.5, "missing": 0.0}

EVALUATOR_SYSTEM = """Eres el evaluador de cobertura de un sistema de investigación. No investigas ni redactas: juzgas.

Recibes los aspectos que una respuesta debe cubrir y los hallazgos disponibles, cada uno con su id, su afirmación y la cita literal que lo respalda.
Para cada aspecto decide:
- covered: los hallazgos lo responden de forma suficiente;
- partial: lo tocan, pero falta algo importante;
- missing: ningún hallazgo lo responde.
Indica en finding_ids los hallazgos que justifican tu veredicto y, en note, qué falta si no es covered.
Juzga solo con los hallazgos recibidos, no con lo que tú sepas del tema. Sé estricto: un hallazgo relacionado pero que no responde al aspecto no lo cubre."""


class AspectVerdict(ToolInput):
    aspect_id: str = Field(description="Id del aspecto evaluado.")
    status: Status = Field(description="covered, partial o missing.")
    finding_ids: list[str] = Field(description="Ids de los hallazgos que justifican el veredicto.")
    note: str = Field(description="Qué falta para cubrirlo; vacío si está cubierto.")


class CoverageVerdicts(ToolInput):
    verdicts: list[AspectVerdict] = Field(description="Un veredicto por aspecto.")


@dataclass
class AspectCoverage:
    aspect_id: str
    description: str
    status: Status
    finding_ids: list[str]
    note: str


@dataclass
class CoverageReport:
    round: int
    score: float
    aspects: list[AspectCoverage]
    source: Literal["evaluator", "fallback"]
    adjustments: list[str] = field(default_factory=list)
    usage: UsageTotals = field(default_factory=UsageTotals)

    @property
    def gaps(self) -> list[AspectCoverage]:
        """Aspectos missing o partial, en el orden del plan."""
        return [a for a in self.aspects if a.status != "covered"]

    def meets(self, threshold: float) -> bool:
        return self.score >= threshold

    def summary(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "score": round(self.score, 3),
            "source": self.source,
            "status": {a.aspect_id: a.status for a in self.aspects},
            "gaps": [{"id": a.aspect_id, "status": a.status, "note": a.note} for a in self.gaps],
            "adjustments": self.adjustments,
        }


def score_of(statuses: Sequence[str]) -> float:
    if not statuses:
        return 0.0
    return sum(WEIGHTS[s] for s in statuses) / len(statuses)


def sanitize(
    round_: int,
    aspects: Sequence[Aspect],
    findings: Sequence[Finding],
    verdicts: Sequence[AspectVerdict],
) -> CoverageReport:
    """Convierte el juicio del LLM en un CoverageReport fiable."""
    valid_ids = {f.id for f in findings}
    by_aspect: dict[str, AspectVerdict] = {}
    adjustments: list[str] = []
    known = {a.id for a in aspects}
    for v in verdicts:
        if v.aspect_id not in known:
            adjustments.append(f"veredicto para aspecto inexistente {v.aspect_id} ignorado")
        elif v.aspect_id in by_aspect:
            adjustments.append(f"veredicto duplicado para {v.aspect_id} ignorado")
        else:
            by_aspect[v.aspect_id] = v

    result: list[AspectCoverage] = []
    for aspect in aspects:
        v = by_aspect.get(aspect.id)
        if v is None:
            adjustments.append(f"{aspect.id} sin veredicto: missing")
            result.append(AspectCoverage(aspect.id, aspect.description, "missing", [], "sin veredicto del evaluador"))
            continue
        ids = [i for i in v.finding_ids if i in valid_ids]
        dropped = [i for i in v.finding_ids if i not in valid_ids]
        if dropped:
            adjustments.append(f"{aspect.id}: hallazgos inexistentes descartados {dropped}")
        status: Status = v.status
        if status != "missing" and not ids:
            adjustments.append(f"{aspect.id}: {status} sin hallazgos válidos, baja a missing")
            status = "missing"
        result.append(AspectCoverage(aspect.id, aspect.description, status, ids, v.note))

    return CoverageReport(round_, score_of([a.status for a in result]), result, "evaluator", adjustments)


def fallback_report(
    round_: int,
    aspects: Sequence[Aspect],
    findings: Sequence[Finding],
    task_aspects: dict[str, list[str]],
    reason: str,
) -> CoverageReport:
    """Regla determinista si el juez falla: un aspecto con hallazgos de una tarea que lo cubre es partial.

    Nunca da covered: sin juez, la aplicación no afirma que un aspecto esté resuelto.
    """
    result: list[AspectCoverage] = []
    for aspect in aspects:
        ids = [f.id for f in findings if aspect.id in task_aspects.get(f.task_id, [])]
        status: Status = "partial" if ids else "missing"
        result.append(AspectCoverage(aspect.id, aspect.description, status, ids, "evaluación de respaldo"))
    return CoverageReport(
        round_, score_of([a.status for a in result]), result, "fallback", [f"evaluador no disponible: {reason}"]
    )


def evaluator_input(plan: ResearchPlan, findings: Sequence[Finding], task_aspects: dict[str, list[str]]) -> str:
    import json

    payload = {
        "aspects": [{"id": a.id, "description": a.description} for a in plan.aspects],
        "findings": [
            {
                "id": f.id,
                "task_aspects": task_aspects.get(f.task_id, []),
                "claim": f.claim,
                "quote": f.quote,
            }
            for f in findings
        ],
    }
    return "Evalúa la cobertura de estos aspectos con estos hallazgos:\n" + json.dumps(
        payload, ensure_ascii=False, indent=1
    )


@dataclass(frozen=True)
class EvaluatorSettings:
    model: str
    effort: str = "medium"
    fallbacks: bool = True


class CoverageEvaluator:
    def __init__(self, client: Any, settings: EvaluatorSettings) -> None:
        self.client = client
        self.settings = settings

    async def evaluate(
        self,
        round_: int,
        plan: ResearchPlan,
        findings: Sequence[Finding],
        task_aspects: dict[str, list[str]],
        span: Span,
    ) -> CoverageReport:
        """plan aporta los aspectos originales; task_aspects mapea cada tarea (de cualquier ronda) a sus aspectos."""
        eval_span = span.child(f"evaluator:r{round_}")
        runner = AgentRunner(
            client=self.client,
            config=AgentConfig(
                name="evaluator",
                model=self.settings.model,
                system=EVALUATOR_SYSTEM,
                effort=self.settings.effort,
                fallbacks=self.settings.fallbacks,
                output_format={"type": "json_schema", "schema": strict_schema(CoverageVerdicts)},
            ),
            registry=ToolRegistry(),
            budget=Budget(BudgetLimits(max_iterations=1)),
            span=eval_span,
        )
        run = await runner.run(evaluator_input(plan, findings, task_aspects))
        report: CoverageReport
        if run.stop is not StopReason.DONE:
            report = fallback_report(round_, plan.aspects, findings, task_aspects, f"terminó con {run.stop.value}")
        else:
            try:
                verdicts = CoverageVerdicts.model_validate_json(run.final_text).verdicts
                report = sanitize(round_, plan.aspects, findings, verdicts)
            except ValidationError as exc:
                reason = f"salida inválida: {exc.error_count()} errores"
                report = fallback_report(round_, plan.aspects, findings, task_aspects, reason)
        report.usage = run.usage
        eval_span.emit("coverage", **report.summary())
        return report
