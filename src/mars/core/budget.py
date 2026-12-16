"""Presupuestos del ciclo: iteraciones, llamadas a herramientas, tiempo y coste.

El Budget es determinista: decide solo con contadores y un reloj inyectable,
de modo que cada límite se puede probar sin llamar al modelo.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .types import StopReason, UsageTotals

# USD por millón de tokens: (entrada, salida, lectura de caché, escritura de caché).
# Estimaciones para el control de presupuesto, no para facturación.
# La escritura de caché (TTL 5 min) se calcula como 1,25 x la entrada.
PRICING: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}


def estimate_cost(model: str, usage: Any) -> float:
    """Coste estimado de una respuesta a partir de su objeto usage."""
    prices = PRICING.get(model)
    if prices is None:
        return 0.0
    p_in, p_out, p_read, p_write = prices
    return (
        (getattr(usage, "input_tokens", 0) or 0) * p_in
        + (getattr(usage, "output_tokens", 0) or 0) * p_out
        + (getattr(usage, "cache_read_input_tokens", 0) or 0) * p_read
        + (getattr(usage, "cache_creation_input_tokens", 0) or 0) * p_write
    ) / 1_000_000


@dataclass(frozen=True)
class BudgetLimits:
    """Límites de un agente. None desactiva el límite."""

    max_iterations: int = 20
    max_tool_calls: int | None = None
    max_wall_seconds: float | None = None
    max_cost_usd: float | None = None


@dataclass
class Budget:
    """Lleva la cuenta del consumo de un agente y decide cuándo parar."""

    limits: BudgetLimits
    clock: Callable[[], float] = time.monotonic
    iterations: int = 0
    tool_calls: int = 0
    usage: UsageTotals = field(default_factory=UsageTotals)
    _started_at: float | None = None

    def start(self) -> None:
        if self._started_at is None:
            self._started_at = self.clock()

    @property
    def elapsed(self) -> float:
        if self._started_at is None:
            return 0.0
        return self.clock() - self._started_at

    def remaining_seconds(self) -> float | None:
        if self.limits.max_wall_seconds is None:
            return None
        return max(0.0, self.limits.max_wall_seconds - self.elapsed)

    def check_before_model_call(self) -> StopReason | None:
        """Devuelve el motivo de parada si no se debe hacer otra llamada al modelo."""
        if self.iterations >= self.limits.max_iterations:
            return StopReason.MAX_ITERATIONS
        remaining = self.remaining_seconds()
        if remaining is not None and remaining <= 0:
            return StopReason.TIMEOUT
        if self.limits.max_cost_usd is not None and self.usage.cost_usd >= self.limits.max_cost_usd:
            return StopReason.BUDGET
        return None

    def record_model_call(self, model: str, usage: Any) -> float:
        """Suma una llamada al modelo. Devuelve su coste estimado."""
        self.iterations += 1
        cost = estimate_cost(model, usage)
        self.usage.input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.usage.output_tokens += getattr(usage, "output_tokens", 0) or 0
        self.usage.cache_read_input_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.usage.cache_creation_input_tokens += (
            getattr(usage, "cache_creation_input_tokens", 0) or 0
        )
        self.usage.cost_usd += cost
        return cost

    def try_consume_tool_call(self) -> bool:
        """Reserva una llamada a herramienta. False si el límite ya se alcanzó."""
        if self.limits.max_tool_calls is not None and self.tool_calls >= self.limits.max_tool_calls:
            return False
        self.tool_calls += 1
        return True
