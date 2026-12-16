"""Subagente aislado: un encargo, un historial nuevo, sus herramientas y su presupuesto.

Aislamiento (garantía de la fase 2):
- el historial empieza solo con el TaskSpec; no ve la pregunta original,
  el historial del coordinador ni a otros subagentes;
- sus herramientas son search, fetch_url y submit_findings, nunca delegate;
- tiene su propio Budget y su propio span hijo en la traza;
- solo puede citar evidencia que él mismo descargó.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..core import AgentConfig, AgentRunner, Budget, BudgetLimits, Tool, ToolRegistry
from ..guardrails import HookBus
from ..observability import Span
from ..tools.fetch import FetchInput, fetch_url
from ..tools.search import SearchBackend, make_search_tool
from .contracts import DiscardedFinding, Finding, SubagentResult, SubmitFindingsInput, TaskSpec
from .evidence import EvidenceStore
from .prompts import SUBAGENT_SYSTEM, data_hint, subagent_brief

if TYPE_CHECKING:
    from ..datasources import DataToolkit

Fetcher = Callable[[FetchInput], Awaitable[str]]


@dataclass(frozen=True)
class SubagentSettings:
    model: str
    effort: str
    limits: BudgetLimits
    max_sources: int = 5
    fallbacks: bool = True


class Subagent:
    def __init__(
        self,
        client: Any,
        settings: SubagentSettings,
        evidence: EvidenceStore,
        parent_span: Span,
        search_backend: SearchBackend | None = None,
        fetcher: Fetcher = fetch_url,
        hooks: HookBus | None = None,
        toolkit: DataToolkit | None = None,
    ) -> None:
        self.client = client
        self.settings = settings
        self.evidence = evidence
        self.parent_span = parent_span
        self.search_backend = search_backend
        self.fetcher = fetcher
        self.hooks = hooks
        self.toolkit = toolkit

    def _tools(self, task: TaskSpec, findings: list[Finding], discarded: list[DiscardedFinding], span: Span) -> ToolRegistry:
        evidence = self.evidence
        fetcher = self.fetcher

        async def fetch_with_evidence(args: FetchInput) -> str:
            text = await fetcher(args)
            ev = evidence.add(owner=task.id, url=args.url, text=text)
            span.emit("evidence", evidence_id=ev.id, url=ev.url, chars=len(text), content_hash=ev.content_hash)
            return f"evidence_id: {ev.id}\n{text}"

        async def submit_findings(args: SubmitFindingsInput) -> str:
            accepted: list[str] = []
            rejected: list[str] = []
            for item in args.findings:
                result = evidence.validate(task.id, item)
                if isinstance(result, Finding):
                    findings.append(result)
                    accepted.append(result.id)
                    span.emit("finding_accepted", finding_id=result.id, evidence_id=result.evidence_id)
                else:
                    discarded.append(result)
                    rejected.append(f"- «{item.claim[:80]}»: {result.reason}")
                    span.emit("finding_discarded", reason=result.reason, claim=item.claim)
            lines = [f"Aceptados: {', '.join(accepted) if accepted else 'ninguno'}."]
            if rejected:
                lines.append("Rechazados (corrige o descarta):")
                lines.extend(rejected)
            return "\n".join(lines)

        tools = [
            Tool(
                name="fetch_url",
                description="Descarga una página web y devuelve su evidence_id y su texto. Solo URLs http(s).",
                input_model=FetchInput,
                handler=fetch_with_evidence,
                timeout_seconds=30.0,
            ),
            Tool(
                name="submit_findings",
                description=(
                    "Entrega hallazgos respaldados por evidencia. La aplicación comprueba que el "
                    "evidence_id es tuyo y que la cita aparece literalmente en él."
                ),
                input_model=SubmitFindingsInput,
                handler=submit_findings,
                timeout_seconds=10.0,
            ),
        ]
        if self.search_backend is not None:
            tools.append(make_search_tool(self.search_backend))
        if self.toolkit is not None:
            tools.extend(self.toolkit.tools(task.id, evidence, span, findings.append))
        return ToolRegistry(tools)

    async def run(self, task: TaskSpec) -> SubagentResult:
        span = self.parent_span.child(f"subagent:{task.id}")
        findings: list[Finding] = []
        discarded: list[DiscardedFinding] = []
        search_hint = " con search" if self.search_backend is not None else ""
        runner = AgentRunner(
            client=self.client,
            config=AgentConfig(
                name=f"subagent:{task.id}",
                model=self.settings.model,
                system=SUBAGENT_SYSTEM.format(
                    search_hint=search_hint,
                    data_hint=data_hint(sorted(self.toolkit.tool_names)) if self.toolkit else "",
                ),
                effort=self.settings.effort,
                fallbacks=self.settings.fallbacks,
            ),
            registry=self._tools(task, findings, discarded, span),
            budget=Budget(self.settings.limits),
            span=span,
            hooks=self.hooks,
        )
        # Historial nuevo: solo el encargo.
        run = await runner.run(subagent_brief(task.objective, task.aspects, self.settings.max_sources))
        result = SubagentResult(
            task_id=task.id,
            stop=run.stop,
            findings=findings,
            discarded=discarded,
            usage=run.usage,
            iterations=run.iterations,
            tool_calls=run.tool_calls,
        )
        span.emit(
            "subagent_result",
            task_id=task.id,
            stop=run.stop.value,
            findings=len(findings),
            discarded=len(discarded),
        )
        return result
