"""Coordinador: planifica, delega y sintetiza. No investiga.

Su única herramienta es delegate. Dentro de delegate es la aplicación la que
conduce la investigación (fase 4):

1. valida el plan y ejecuta una ronda de subagentes;
2. evalúa la cobertura de los aspectos del plan original;
3. si coverage < umbral y quedan rondas, pide un plan de refinamiento solo
   para los huecos, lo valida y lo ejecuta; vuelve a 2;
4. devuelve al coordinador todos los hallazgos validados y la cobertura final.

Así el número de rondas no depende de que el modelo decida refinar. Para el
benchmark de la fase 3 el plan también se puede generar aparte (propose_plan)
y ejecutar tal cual (run_plan).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ..core import AgentConfig, AgentRunner, Budget, BudgetLimits, StopReason, Tool, ToolRegistry, UsageTotals
from ..core.tools import strict_schema
from ..evaluation.coverage import CoverageEvaluator, CoverageReport, EvaluatorSettings
from ..execution import Executor, SequentialExecutor, make_executor
from ..observability import Span, Tracer
from ..tools.search import SearchBackend
from .contracts import (
    Evidence,
    Finding,
    PlanError,
    ResearchPlan,
    SubagentResult,
    renumber_tasks,
    validate_plan,
    validate_refinement,
)
from .evidence import EvidenceStore
from .prompts import COORDINATOR_SYSTEM, PLANNER_SYSTEM, REFINER_SYSTEM
from .subagent import Fetcher, Subagent, SubagentSettings, fetch_url


@dataclass(frozen=True)
class CoordinatorSettings:
    model: str
    effort: str
    limits: BudgetLimits
    min_tasks: int = 2
    max_tasks: int = 6
    max_delegations: int = 1
    fallbacks: bool = True
    coverage_threshold: float = 0.8
    max_refinement_rounds: int = 2


def sum_usage(items: list[UsageTotals]) -> UsageTotals:
    total = UsageTotals()
    for u in items:
        total.input_tokens += u.input_tokens
        total.output_tokens += u.output_tokens
        total.cache_read_input_tokens += u.cache_read_input_tokens
        total.cache_creation_input_tokens += u.cache_creation_input_tokens
        total.cost_usd += u.cost_usd
    return total


@dataclass
class PlanRun:
    """Resultado de ejecutar un plan dado con un Executor (sin síntesis)."""

    mode: str
    wall_s: float
    results: list[SubagentResult]
    evidence: list[Evidence]

    @property
    def findings(self) -> list[Finding]:
        return [f for r in self.results for f in r.findings]

    @property
    def usage(self) -> UsageTotals:
        return sum_usage([r.usage for r in self.results])


@dataclass
class ResearchReport:
    question: str
    text: str
    stop: StopReason
    trace_id: str
    plans: list[ResearchPlan] = field(default_factory=list)
    subagent_results: list[SubagentResult] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    coverage: list[CoverageReport] = field(default_factory=list)
    coordinator_usage: UsageTotals = field(default_factory=UsageTotals)
    support_usage: UsageTotals = field(default_factory=UsageTotals)  # planificador, refinador y evaluador

    @property
    def findings(self) -> list[Finding]:
        return [f for r in self.subagent_results for f in r.findings]

    @property
    def rounds(self) -> int:
        return len(self.plans)

    @property
    def final_coverage(self) -> CoverageReport | None:
        return self.coverage[-1] if self.coverage else None

    @property
    def uncovered(self) -> list[tuple[str, str, str]]:
        """(id, descripción, estado) de los aspectos que no quedaron cubiertos."""
        final = self.final_coverage
        return [(a.aspect_id, a.description, a.status) for a in final.gaps] if final else []

    @property
    def total_usage(self) -> UsageTotals:
        return sum_usage([self.coordinator_usage, self.support_usage, *(r.usage for r in self.subagent_results)])

    def full_text(self) -> str:
        """Informe del coordinador más una sección, generada por la aplicación, con lo que no se cubrió."""
        if not self.uncovered:
            return self.text
        final = self.final_coverage
        lines = [
            self.text.rstrip(),
            "",
            f"Aspectos sin cubrir según la evaluación de cobertura "
            f"(cobertura {final.score:.0%} tras {self.rounds} ronda(s)):",
        ]
        lines.extend(f"- {aid} ({status}): {desc}" for aid, desc, status in self.uncovered)
        return "\n".join(lines)


@dataclass
class _ResearchState:
    """Estado acumulado de una investigación a lo largo de sus rondas."""

    evidence: EvidenceStore
    plans: list[ResearchPlan] = field(default_factory=list)
    results: list[SubagentResult] = field(default_factory=list)
    coverage: list[CoverageReport] = field(default_factory=list)
    support_usage: list[UsageTotals] = field(default_factory=list)

    @property
    def findings(self) -> list[Finding]:
        return [f for r in self.results for f in r.findings]

    @property
    def task_aspects(self) -> dict[str, list[str]]:
        return {t.id: list(t.aspects) for p in self.plans for t in p.tasks}


class Coordinator:
    def __init__(
        self,
        client: Any,
        settings: CoordinatorSettings,
        subagent_settings: SubagentSettings,
        tracer: Tracer,
        executor: Executor | None = None,
        search_backend: SearchBackend | None = None,
        fetcher: Fetcher = fetch_url,
        evaluator: CoverageEvaluator | None = None,
    ) -> None:
        self.client = client
        self.settings = settings
        self.subagent_settings = subagent_settings
        self.tracer = tracer
        self.executor = executor or SequentialExecutor()
        self.search_backend = search_backend
        self.fetcher = fetcher
        # Sin evaluador no hay rondas de refinamiento (comportamiento de la fase 2).
        self.evaluator = evaluator

    @classmethod
    def from_settings(cls, settings: Any, client: Any, tracer: Tracer, **kwargs: Any) -> Coordinator:
        """Construye el coordinador a partir de mars.core.config.Settings."""
        m, b, p, e, c = settings.models, settings.budget, settings.planning, settings.execution, settings.coverage
        kwargs.setdefault("executor", make_executor(e.mode, e.max_concurrency, e.task_timeout_seconds))
        kwargs.setdefault(
            "evaluator", CoverageEvaluator(client, EvaluatorSettings(model=m.coordinator, effort=m.evaluator_effort))
        )
        return cls(
            client=client,
            settings=CoordinatorSettings(
                model=m.coordinator,
                effort=m.coordinator_effort,
                limits=b.coordinator.limits(),
                min_tasks=p.min_tasks,
                max_tasks=p.max_tasks,
                coverage_threshold=c.threshold,
                max_refinement_rounds=c.max_refinement_rounds,
            ),
            subagent_settings=SubagentSettings(
                model=m.subagent,
                effort=m.subagent_effort,
                limits=b.subagent.limits(),
                max_sources=p.max_sources_per_task,
            ),
            tracer=tracer,
            **kwargs,
        )

    # --- Ejecución de un plan -------------------------------------------------

    async def execute_plan(
        self, plan: ResearchPlan, span: Span, evidence: EvidenceStore, executor: Executor | None = None
    ) -> list[SubagentResult]:
        """Ejecuta un plan ya validado: un subagente aislado por tarea."""
        executor = executor or self.executor
        subagent = Subagent(
            client=self.client,
            settings=self.subagent_settings,
            evidence=evidence,
            parent_span=span,
            search_backend=self.search_backend,
            fetcher=self.fetcher,
        )
        span.emit("plan", plan=plan.model_dump(), mode=executor.mode)
        started = time.monotonic()
        results = await executor.run(plan.tasks, subagent.run)
        span.emit(
            "delegate_result",
            mode=executor.mode,
            tasks=len(results),
            findings=sum(len(r.findings) for r in results),
            wall_s=round(time.monotonic() - started, 3),
            task_elapsed_s={r.task_id: round(r.elapsed_s, 3) for r in results},
        )
        return results

    async def run_plan(self, plan: ResearchPlan, executor: Executor | None = None) -> PlanRun:
        """Ejecuta un plan dado sin síntesis. Lo usa el benchmark para comparar modos."""
        validate_plan(plan, min_tasks=self.settings.min_tasks, max_tasks=self.settings.max_tasks)
        executor = executor or self.executor
        span = self.tracer.span(f"plan-run:{executor.mode}")
        evidence = EvidenceStore()
        started = time.monotonic()
        results = await self.execute_plan(plan, span, evidence, executor)
        return PlanRun(executor.mode, time.monotonic() - started, results, evidence.all())

    # --- Planes con salida estructurada -------------------------------------

    async def _structured_plan(
        self,
        name: str,
        system: str,
        prompt: str,
        validate: Callable[[ResearchPlan], None],
        max_attempts: int,
    ) -> tuple[ResearchPlan, UsageTotals]:
        """Pide un ResearchPlan con salida estructurada; si no es válido, pide corrección con el error."""
        cfg = self.settings
        span = self.tracer.span(name)
        config = AgentConfig(
            name=name,
            model=cfg.model,
            system=system,
            effort=cfg.effort,
            fallbacks=cfg.fallbacks,
            output_format={"type": "json_schema", "schema": strict_schema(ResearchPlan)},
        )
        usages: list[UsageTotals] = []
        messages: list[Any] = []
        last_error = "sin intentos"
        for _ in range(max_attempts):
            runner = AgentRunner(self.client, config, ToolRegistry(), Budget(BudgetLimits(max_iterations=1)), span)
            run = await runner.run(prompt, messages=messages)
            usages.append(run.usage)
            messages = run.messages
            if run.stop is not StopReason.DONE:
                raise PlanError(f"{name} terminó con {run.stop.value}: {run.detail or ''}".strip())
            try:
                plan = ResearchPlan.model_validate_json(run.final_text)
                validate(plan)
            except (ValidationError, PlanError) as exc:
                last_error = str(exc)
                span.emit("plan_rejected", error=last_error)
                prompt = f"{last_error}\nCorrige el plan y devuélvelo completo."
                continue
            span.emit("plan", plan=plan.model_dump(), mode="proposed")
            return plan, sum_usage(usages)
        raise PlanError(f"no se obtuvo un plan válido en {max_attempts} intentos: {last_error}")

    async def propose_plan(self, question: str, max_attempts: int = 2) -> tuple[ResearchPlan, UsageTotals]:
        """Genera el plan inicial de una pregunta."""
        cfg = self.settings
        return await self._structured_plan(
            "planner",
            PLANNER_SYSTEM.format(min_tasks=cfg.min_tasks, max_tasks=cfg.max_tasks),
            question,
            lambda p: validate_plan(p, min_tasks=cfg.min_tasks, max_tasks=cfg.max_tasks),
            max_attempts,
        )

    async def propose_refinement(
        self, report: CoverageReport, round_: int, max_attempts: int = 2
    ) -> tuple[ResearchPlan, UsageTotals]:
        """Plan para los huecos. El refinador recibe solo los aspectos missing y partial."""
        cfg = self.settings
        gaps = [a.aspect_id for a in report.gaps]
        prompt = "Aspectos pendientes:\n" + json.dumps(
            [{"id": a.aspect_id, "description": a.description, "status": a.status, "note": a.note} for a in report.gaps],
            ensure_ascii=False,
            indent=1,
        )
        plan, usage = await self._structured_plan(
            f"refiner:r{round_}",
            REFINER_SYSTEM.format(max_tasks=cfg.max_tasks),
            prompt,
            lambda p: validate_refinement(p, gaps, max_tasks=cfg.max_tasks),
            max_attempts,
        )
        return renumber_tasks(plan, round_), usage

    # --- Rondas de investigación ----------------------------------------------

    async def research(self, plan: ResearchPlan, span: Span, state: _ResearchState) -> None:
        """Ronda inicial y, mientras la cobertura no alcance el umbral, rondas de refinamiento."""
        cfg = self.settings
        state.plans.append(plan)
        state.results.extend(await self.execute_plan(plan, span, state.evidence))
        if self.evaluator is None:
            return

        original = plan
        for round_ in range(1, cfg.max_refinement_rounds + 2):
            report = await self.evaluator.evaluate(round_, original, state.findings, state.task_aspects, span)
            state.coverage.append(report)
            state.support_usage.append(report.usage)
            if report.meets(cfg.coverage_threshold):
                span.emit("refinement_stop", reason="threshold", round=round_, score=round(report.score, 3))
                return
            if report.source == "fallback":
                # Sin juez no se sabe qué falta: refinar sería gastar rondas a ciegas.
                span.emit("refinement_stop", reason="evaluator_unavailable", round=round_, score=round(report.score, 3))
                return
            if round_ > cfg.max_refinement_rounds:
                span.emit("refinement_stop", reason="max_rounds", round=round_, score=round(report.score, 3))
                return
            try:
                refinement, usage = await self.propose_refinement(report, round_ + 1)
            except PlanError as exc:
                span.emit("refinement_stop", reason="invalid_refinement", round=round_, error=str(exc))
                return
            state.support_usage.append(usage)
            state.plans.append(refinement)
            state.results.extend(await self.execute_plan(refinement, span, state.evidence))

    # --- Flujo completo ---------------------------------------------------------

    async def run(self, question: str) -> ResearchReport:
        span = self.tracer.span("coordinator")
        state = _ResearchState(evidence=EvidenceStore())
        cfg = self.settings
        delegations = 0

        async def delegate(plan: ResearchPlan) -> str:
            nonlocal delegations
            if delegations >= cfg.max_delegations:
                raise ValueError(
                    f"ya se delegó (máximo {cfg.max_delegations}); la aplicación ya ejecutó las rondas de "
                    "refinamiento: redacta el informe con los hallazgos recibidos"
                )
            validate_plan(plan, min_tasks=cfg.min_tasks, max_tasks=cfg.max_tasks)
            delegations += 1
            await self.research(plan, span, state)
            final = state.coverage[-1] if state.coverage else None
            payload = {
                "rounds": len(state.plans),
                "results": [r.for_coordinator() for r in state.results],
                "coverage": final.summary() if final else None,
                "uncovered_aspects": [a.aspect_id for a in final.gaps] if final else [],
            }
            return json.dumps(payload, ensure_ascii=False, indent=1)

        runner = AgentRunner(
            client=self.client,
            config=AgentConfig(
                name="coordinator",
                model=cfg.model,
                system=COORDINATOR_SYSTEM.format(min_tasks=cfg.min_tasks, max_tasks=cfg.max_tasks),
                effort=cfg.effort,
                fallbacks=cfg.fallbacks,
            ),
            registry=ToolRegistry(
                [
                    Tool(
                        name="delegate",
                        description=(
                            "Envía el plan a la aplicación: aspectos a cubrir y tareas independientes. "
                            "La aplicación valida el plan, ejecuta un subagente por tarea, evalúa la "
                            "cobertura, refina si hace falta y devuelve todos los hallazgos validados "
                            "(id, afirmación, cita, URL) con la cobertura final."
                        ),
                        input_model=ResearchPlan,
                        handler=delegate,
                        # El límite real lo pone el tiempo restante del coordinador.
                        timeout_seconds=3600.0,
                        max_result_chars=200_000,
                    )
                ]
            ),
            budget=Budget(cfg.limits),
            span=span,
        )
        run = await runner.run(question)
        return ResearchReport(
            question=question,
            text=run.final_text,
            stop=run.stop,
            trace_id=self.tracer.trace_id,
            plans=state.plans,
            subagent_results=state.results,
            evidence=state.evidence.all(),
            coverage=state.coverage,
            coordinator_usage=run.usage,
            support_usage=sum_usage(state.support_usage),
        )
