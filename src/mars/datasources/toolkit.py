"""Herramientas de datos para un subagente: una por endpoint, más compute.

- api_*: consulta la API, guarda los registros como Evidence y devuelve al
  modelo un evidence_id con un resumen (número de registros, campos, muestra).
  Los registros completos se quedan en la aplicación.
- compute: el subagente pide una operación sobre una evidencia de datos; la
  aplicación la calcula y registra el resultado como hallazgo (F#) cuya cifra
  escribe ella, no el modelo.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..core import Tool
from .compute import ComputeError, ComputeInput, claim_of, describe, run_computation
from .connector import ApiConnector, DataSourceError, check_params, input_model

if TYPE_CHECKING:
    from ..agents.contracts import Finding
    from ..agents.evidence import EvidenceStore
    from ..observability import Span

SAMPLE_RECORDS = 5
FULL_TEXT_MAX_CHARS = 4_000


def summarize(records: list[dict[str, Any]]) -> str:
    """Lo que ve el modelo de una respuesta: estructura y muestra; los datos completos solo si son pocos."""
    fields: dict[str, str] = {}
    for r in records:
        for key, value in r.items():
            if isinstance(value, dict):
                for sub, sv in value.items():
                    fields.setdefault(f"{key}.{sub}", type(sv).__name__)
            else:
                fields.setdefault(key, type(value).__name__)
    full = json.dumps(records, ensure_ascii=False)
    lines = [f"registros: {len(records)}", "campos: " + ", ".join(f"{k} ({t})" for k, t in fields.items())]
    if len(full) <= FULL_TEXT_MAX_CHARS:
        lines.append("datos:\n" + full)
    else:
        lines.append(f"muestra (primeros {SAMPLE_RECORDS}):\n" + json.dumps(records[:SAMPLE_RECORDS], ensure_ascii=False))
        lines.append("Para cifras sobre todos los registros usa compute con este evidence_id.")
    return "\n".join(lines)


class DataToolkit:
    def __init__(self, connectors: list[ApiConnector]) -> None:
        self.connectors = connectors
        self._by_tool = {tool: c for c in connectors for tool in c.endpoints}
        if len(self._by_tool) != sum(len(c.endpoints) for c in connectors):
            raise ValueError("dos endpoints usan el mismo nombre de herramienta")

    @property
    def tool_names(self) -> frozenset[str]:
        """Herramientas que añade: los endpoints y compute (para la lista permitida de los subagentes)."""
        return frozenset({*self._by_tool, "compute"}) if self._by_tool else frozenset()

    def param_checks(self) -> dict[str, Callable[[dict[str, Any]], str | None]]:
        """Comprobación de rangos por herramienta, para el guardrail pre_tool_use."""
        return {
            tool: (lambda params, e=c.endpoints[tool]: check_params(e, params)) for tool, c in self._by_tool.items()
        }

    def hint(self) -> str:
        """Descripción de las fuentes de datos para los prompts del planificador y del coordinador."""
        if not self._by_tool:
            return ""
        lines = ["Fuentes de datos internas disponibles para los subagentes (consultas tipadas, no páginas web):"]
        for c in self.connectors:
            for tool, e in c.endpoints.items():
                params = ", ".join(p.name for p in e.params) or "sin parámetros"
                lines.append(f"- {tool} ({c.settings.name}): {e.description} Parámetros: {params}.")
        lines.append("Para preguntas sobre esos datos, encarga tareas que los consulten y calculen cifras con compute.")
        return "\n".join(lines)

    def tools(
        self, task_id: str, evidence: EvidenceStore, span: Span, on_finding: Callable[[Finding], None]
    ) -> list[Tool]:
        """Herramientas para un subagente. on_finding recibe cada hallazgo calculado (va a su SubagentResult)."""
        if not self._by_tool:
            return []
        tools = [self._endpoint_tool(tool, c, task_id, evidence, span) for tool, c in self._by_tool.items()]
        tools.append(self._compute_tool(task_id, evidence, span, on_finding))
        return tools

    def _endpoint_tool(self, tool: str, connector: ApiConnector, task_id: str, evidence: EvidenceStore, span: Span) -> Tool:
        endpoint = connector.endpoints[tool]
        model = input_model(endpoint)

        async def handler(args: Any) -> str:
            try:
                response = await connector.fetch(tool, args.model_dump())
            except (DataSourceError, ComputeError) as exc:
                raise RuntimeError(str(exc)) from None
            ev = evidence.add(owner=task_id, url=response.url, text=response.text)
            span.emit(
                "evidence",
                evidence_id=ev.id,
                url=ev.url,
                chars=len(ev.text),
                content_hash=ev.content_hash,
                kind="data",
                records=len(response.records),
            )
            return f"evidence_id: {ev.id}\nfuente: {connector.settings.name} {endpoint.path}\n{summarize(response.records)}"

        return Tool(
            name=tool,
            description=f"{endpoint.description} Devuelve un evidence_id y un resumen de los registros.",
            input_model=model,
            handler=handler,
            timeout_seconds=connector.settings.timeout_seconds + 5,
        )

    def _compute_tool(
        self, task_id: str, evidence: EvidenceStore, span: Span, on_finding: Callable[[Finding], None]
    ) -> Tool:
        async def compute(args: ComputeInput) -> str:
            ev = evidence.get(args.evidence_id)
            if ev is None or ev.owner != task_id:
                raise ValueError(f"la evidencia {args.evidence_id} no existe o no es de esta tarea")
            try:
                records = json.loads(ev.text)
                if not isinstance(records, list):
                    raise ComputeError("la evidencia no es de datos")
                outcome = run_computation(records, args)
            except (json.JSONDecodeError, ComputeError) as exc:
                raise ValueError(f"no se puede calcular sobre {args.evidence_id}: {exc}") from None
            finding = evidence.add_computed(
                task_id=task_id,
                evidence_id=ev.id,
                claim=claim_of(args, outcome),
                quote=describe(args, ev.id),
                computation=args.model_dump(),
            )
            on_finding(finding)
            span.emit("finding_accepted", finding_id=finding.id, evidence_id=ev.id, kind="computed")
            return f"{finding.id}: {finding.claim}\nCálculo: {finding.quote}"

        return Tool(
            name="compute",
            description=(
                "Calcula una cifra (count, sum, avg, min, max) sobre los registros de una evidencia de datos, "
                "con filtros y agrupación opcionales. La aplicación hace el cálculo y lo registra como hallazgo F#; "
                "no hace falta entregarlo con submit_findings."
            ),
            input_model=ComputeInput,
            handler=compute,
            timeout_seconds=10.0,
        )
