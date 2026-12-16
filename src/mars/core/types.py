"""Tipos comunes del ciclo del agente."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class StopReason(StrEnum):
    """Por qué terminó un ciclo de agente. Lo decide la aplicación, no el modelo."""

    DONE = "done"  # el modelo terminó sin pedir más herramientas
    REFUSED = "refused"  # stop_reason == "refusal"
    TRUNCATED = "truncated"  # stop_reason == "max_tokens"
    MAX_ITERATIONS = "max_iterations"
    BUDGET = "budget"  # coste máximo alcanzado
    TIMEOUT = "timeout"  # tiempo de reloj agotado
    ERROR = "error"  # error de la API tras los reintentos del SDK
    BLOCKED = "blocked"  # una política (hook) bloqueó la sesión antes de empezar


@dataclass
class UsageTotals:
    """Tokens y coste acumulados de un agente."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cost_usd: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass
class ToolOutcome:
    """Resultado de ejecutar una herramienta, listo para convertirse en tool_result."""

    tool_use_id: str
    content: str
    is_error: bool = False

    def to_block(self) -> dict[str, Any]:
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": self.tool_use_id,
            "content": self.content,
        }
        if self.is_error:
            block["is_error"] = True
        return block


@dataclass
class RunResult:
    """Lo que devuelve AgentRunner.run."""

    stop: StopReason
    final_text: str
    iterations: int
    tool_calls: int
    usage: UsageTotals
    messages: list[Any] = field(default_factory=list)
    detail: str | None = None
