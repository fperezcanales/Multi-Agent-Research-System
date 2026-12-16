"""Coordinador: planifica, delega y sintetiza. No investiga.

Su única herramienta es delegate. La aplicación valida el plan, ejecuta los
subagentes con el Executor y le devuelve solo los hallazgos validados de cada
uno, nunca su historial.

Para el benchmark de la fase 3 el plan también se puede generar aparte
(propose_plan) y ejecutar tal cual (run_plan), de modo que el modo secuencial y
el paralelo trabajan exactamente sobre el mismo plan.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ..core import AgentConfig, AgentRunner, Budget, BudgetLimits, StopReason, Tool, ToolRegistry, UsageTotals
from ..core.tools import strict_schema
from ..execution import Executor, SequentialExecutor, make_executor
from ..observability import Span, Tracer
from ..tools.search import SearchBackend
from .contracts import Evidence, Finding, PlanError, ResearchPlan, SubagentResult, validate_plan
from .evidence import EvidenceStore
from .prompts import COORDINATOR_SYSTEM, PLANNER_SYSTEM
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
    coordinator_usage: UsageTotals = field(default_factory=UsageTotals)

    @property
    def findings(self) -> list[Finding]:
        return [f for r in self.subagent_results for f in r.findings]

    @property
    def total_usage(self) -> UsageTotals:
        return sum_usage([self.coordinator_usage, *(r.usage for r in self.subagent_results)])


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
    ) -> None:
        self.client = client
        self.settings = settings
        self.subagent_settings = subagent_settings
        self.tracer = tracer
        self.executor = executor or SequentialExecutor()
        self.search_backend = search_backend
        self.fetcher = fetcher

    @classmethod
    def from_settings(cls, settings: Any, client: Any, tracer: Tracer, **kwargs: Any) -> Coordinator:
        """Construye el coordinador a partir de mars.core.config.Settings."""
        m, b, p, e = settings.models, settings.budget, settings.planning, settings.execution
        kwargs.setdefault("executor", make_executor(e.mode, e.max_concurrency, e.task_timeout_seconds))
        return cls(
            client=client,
            settings=CoordinatorSettings(
                model=m.coordinator,
                effort=m.coordinator_effort,
                limits=b.coordinator.limits(),
                min_tasks=p.min_tasks,
                max_tasks=p.max_tasks,
                max_delegations=p.max_delegations,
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

    async def propose_plan(self, question: str, max_attempts: int = 2) -> tuple[ResearchPlan, UsageTotals]:
        """Genera un plan con salida estructurada y lo valida; si no es válido, pide corrección."""
        cfg = self.settings
        span = self.tracer.span("planner")
        config = AgentConfig(
            name="planner",
            model=cfg.model,
            system=PLANNER_SYSTEM.format(min_tasks=cfg.min_tasks, max_tasks=cfg.max_tasks),
            effort=cfg.effort,
            fallbacks=cfg.fallbacks,
            output_format={"type": "json_schema", "schema": strict_schema(ResearchPlan)},
        )
        usages: list[UsageTotals] = []
        messages: list[Any] = []
        prompt: str = question
        last_error = "sin intentos"
        for _ in range(max_attempts):
            runner = AgentRunner(self.client, config, ToolRegistry(), Budget(BudgetLimits(max_iterations=1)), span)
            run = await runner.run(prompt, messages=messages)
            usages.append(run.usage)
            messages = run.messages
            if run.stop is not StopReason.DONE:
                raise PlanError(f"el planificador terminó con {run.stop.value}: {run.detail or ''}".strip())
            try:
                plan = ResearchPlan.model_validate_json(run.final_text)
                validate_plan(plan, min_tasks=cfg.min_tasks, max_tasks=cfg.max_tasks)
            except (ValidationError, PlanError) as exc:
                last_error = str(exc)
                span.emit("plan_rejected", error=last_error)
                prompt = f"{last_error}\nCorrige el plan y devuélvelo completo."
                continue
            span.emit("plan", plan=plan.model_dump(), mode="proposed")
            return plan, sum_usage(usages)
        raise PlanError(f"no se obtuvo un plan válido en {max_attempts} intentos: {last_error}")

    # --- Flujo completo ---------------------------------------------------------

    async def run(self, question: str) -> ResearchReport:
        span = self.tracer.span("coordinator")
        evidence = EvidenceStore()
        plans: list[ResearchPlan] = []
        results: list[SubagentResult] = []
        cfg = self.settings

        async def delegate(plan: ResearchPlan) -> str:
            if len(plans) >= cfg.max_delegations:
                raise ValueError(
                    f"ya se delegaron {len(plans)} rondas (máximo {cfg.max_delegations}); "
                    "redacta el informe con los hallazgos recibidos"
                )
            validate_plan(plan, min_tasks=cfg.min_tasks, max_tasks=cfg.max_tasks)
            plans.append(plan)
            round_results = await self.execute_plan(plan, span, evidence)
            results.extend(round_results)
            return json.dumps([r.for_coordinator() for r in round_results], ensure_ascii=False, indent=1)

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
                            "La aplicación valida el plan, ejecuta un subagente por tarea y devuelve "
                            "sus hallazgos validados (id, afirmación, cita, URL)."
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
            plans=plans,
            subagent_results=results,
            evidence=evidence.all(),
            coordinator_usage=run.usage,
        )
