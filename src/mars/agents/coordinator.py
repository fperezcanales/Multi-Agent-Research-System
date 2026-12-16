"""Coordinador: planifica, delega y sintetiza. No investiga.

Su única herramienta es delegate. La aplicación valida el plan, ejecuta los
subagentes con el Executor y le devuelve solo los hallazgos validados de cada
uno, nunca su historial.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..core import AgentConfig, AgentRunner, Budget, BudgetLimits, StopReason, Tool, ToolRegistry, UsageTotals
from ..execution import Executor, SequentialExecutor
from ..observability import Tracer
from ..tools.search import SearchBackend
from .contracts import Evidence, Finding, ResearchPlan, SubagentResult, validate_plan
from .evidence import EvidenceStore
from .prompts import COORDINATOR_SYSTEM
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
        total = UsageTotals()
        for u in [self.coordinator_usage, *(r.usage for r in self.subagent_results)]:
            total.input_tokens += u.input_tokens
            total.output_tokens += u.output_tokens
            total.cache_read_input_tokens += u.cache_read_input_tokens
            total.cache_creation_input_tokens += u.cache_creation_input_tokens
            total.cost_usd += u.cost_usd
        return total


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
        m, b, p = settings.models, settings.budget, settings.planning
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

    async def run(self, question: str) -> ResearchReport:
        span = self.tracer.span("coordinator")
        evidence = EvidenceStore()
        plans: list[ResearchPlan] = []
        results: list[SubagentResult] = []
        subagent = Subagent(
            client=self.client,
            settings=self.subagent_settings,
            evidence=evidence,
            parent_span=span,
            search_backend=self.search_backend,
            fetcher=self.fetcher,
        )
        cfg = self.settings

        async def delegate(plan: ResearchPlan) -> str:
            if len(plans) >= cfg.max_delegations:
                raise ValueError(
                    f"ya se delegaron {len(plans)} rondas (máximo {cfg.max_delegations}); "
                    "redacta el informe con los hallazgos recibidos"
                )
            validate_plan(plan, min_tasks=cfg.min_tasks, max_tasks=cfg.max_tasks)
            plans.append(plan)
            span.emit("plan", plan=plan.model_dump())
            round_results = await self.executor.run(plan.tasks, subagent.run)
            results.extend(round_results)
            payload = [r.for_coordinator() for r in round_results]
            span.emit("delegate_result", tasks=len(round_results), findings=sum(len(r.findings) for r in round_results))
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
