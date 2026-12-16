"""HookBus: hooks deterministas en puntos fijos del ciclo (fase 5).

Un hook es una función pura de la aplicación: recibe un HookEvent y devuelve
allow, deny(motivo) o modify(nuevo_valor). Ninguno llama al LLM, así que el
mismo evento produce siempre la misma decisión y cada regla se prueba con
tests unitarios.

Semántica de la cadena: los hooks de un punto se ejecutan en el orden en que se
registraron; un modify pasa su valor al siguiente; el primer deny detiene la
cadena. Cada ejecución emite un evento "hook" en la traza.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from ..observability import Span


class HookPoint(StrEnum):
    PRE_SESSION = "pre_session"
    POST_PLAN = "post_plan"
    PRE_TOOL_USE = "pre_tool_use"
    POST_TOOL_USE = "post_tool_use"
    PRE_DELEGATE = "pre_delegate"
    POST_SUBAGENT = "post_subagent"
    PRE_REPORT = "pre_report"
    ON_LIMIT = "on_limit"


@dataclass(frozen=True)
class Decision:
    kind: Literal["allow", "deny", "modify"]
    reason: str = ""
    value: Any = None

    @property
    def denied(self) -> bool:
        return self.kind == "deny"


def allow() -> Decision:
    return Decision("allow")


def deny(reason: str) -> Decision:
    return Decision("deny", reason)


def modify(value: Any, reason: str) -> Decision:
    return Decision("modify", reason, value)


@dataclass(frozen=True)
class HookEvent:
    point: HookPoint
    agent: str
    value: Any
    meta: dict[str, Any] = field(default_factory=dict)


HookFn = Callable[[HookEvent], Decision]


@dataclass(frozen=True)
class Hook:
    name: str
    point: HookPoint
    fn: HookFn


@dataclass(frozen=True)
class HookOutcome:
    value: Any
    denied: Decision | None = None
    rule: str | None = None  # regla que denegó

    @property
    def allowed(self) -> bool:
        return self.denied is None


class GuardrailDenied(Exception):
    """Una política denegó la acción. El mensaje es el motivo legible."""

    def __init__(self, rule: str, reason: str) -> None:
        super().__init__(f"bloqueado por la política '{rule}': {reason}")
        self.rule = rule
        self.reason = reason


def _summary(value: Any) -> Any:
    """Valor resumido para la traza: nunca el texto completo de una página."""
    if isinstance(value, str):
        return value if len(value) <= 200 else value[:200] + "…"
    return None


class HookBus:
    def __init__(self, hooks: Iterable[Hook] = ()) -> None:
        self._hooks: list[Hook] = []
        for hook in hooks:
            self.register(hook)

    def register(self, hook: Hook) -> None:
        if any(h.name == hook.name and h.point == hook.point for h in self._hooks):
            raise ValueError(f"hook duplicado: {hook.point}/{hook.name}")
        self._hooks.append(hook)

    def hooks_for(self, point: HookPoint) -> list[Hook]:
        return [h for h in self._hooks if h.point == point]

    def run(self, point: HookPoint, value: Any, *, agent: str, span: Span | None = None, **meta: Any) -> HookOutcome:
        for hook in self.hooks_for(point):
            decision = hook.fn(HookEvent(point, agent, value, meta))
            if span is not None:
                span.emit(
                    "hook",
                    point=point.value,
                    rule=hook.name,
                    decision=decision.kind,
                    reason=decision.reason,
                    subject=_summary(meta.get("subject")),
                )
            if decision.kind == "deny":
                return HookOutcome(value, decision, hook.name)
            if decision.kind == "modify":
                value = decision.value
        return HookOutcome(value)

    def check(self, point: HookPoint, value: Any, *, agent: str, span: Span | None = None, **meta: Any) -> Any:
        """Como run, pero un deny se convierte en GuardrailDenied."""
        outcome = self.run(point, value, agent=agent, span=span, **meta)
        if outcome.denied is not None:
            raise GuardrailDenied(outcome.rule or "?", outcome.denied.reason)
        return outcome.value
