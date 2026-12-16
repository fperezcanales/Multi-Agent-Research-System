"""Tracer: un evento por cada paso del ciclo.

Cada evento lleva trace_id (la sesión) y span_id (el agente), con parent_span_id
para reconstruir el árbol coordinador -> subagentes -> herramientas. En la fase 6
estos mismos eventos se persisten en el SessionStore.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def new_id() -> str:
    return uuid.uuid4().hex[:16]


@dataclass(frozen=True)
class TraceEvent:
    seq: int
    ts: float
    trace_id: str
    span_id: str
    parent_span_id: str | None
    agent: str
    type: str
    payload: dict[str, Any]


@dataclass
class Tracer:
    """Recoge eventos en memoria y, opcionalmente, los escribe en un JSONL."""

    trace_id: str = field(default_factory=new_id)
    sink: Path | None = None
    clock: Callable[[], float] = time.time
    events: list[TraceEvent] = field(default_factory=list)

    def span(self, agent: str, parent_span_id: str | None = None) -> Span:
        return Span(self, new_id(), parent_span_id, agent)

    def emit(
        self, span_id: str, parent_span_id: str | None, agent: str, type_: str, payload: dict[str, Any]
    ) -> TraceEvent:
        event = TraceEvent(
            seq=len(self.events),
            ts=self.clock(),
            trace_id=self.trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            agent=agent,
            type=type_,
            payload=payload,
        )
        self.events.append(event)
        if self.sink is not None:
            self.sink.parent.mkdir(parents=True, exist_ok=True)
            with self.sink.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(event), ensure_ascii=False, default=str) + "\n")
        return event

    def of_type(self, type_: str) -> list[TraceEvent]:
        return [e for e in self.events if e.type == type_]


@dataclass(frozen=True)
class Span:
    """Vista de un Tracer ligada a un agente concreto."""

    tracer: Tracer
    span_id: str
    parent_span_id: str | None
    agent: str

    def emit(self, type_: str, **payload: Any) -> TraceEvent:
        return self.tracer.emit(self.span_id, self.parent_span_id, self.agent, type_, payload)

    def child(self, agent: str) -> Span:
        return self.tracer.span(agent, parent_span_id=self.span_id)
