"""AgentRunner: el ciclo modelo -> herramientas -> modelo, controlado por la aplicación.

El modelo decide qué herramienta llamar y cuándo ha terminado. La aplicación
decide si puede hacer otra llamada (Budget), valida y ejecuta cada herramienta
(ToolRegistry) y registra cada paso (Tracer). El mismo runner sirve al
coordinador y a los subagentes de la fase 2.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import anthropic

from ..guardrails.hooks import HookBus, HookPoint
from ..observability.tracer import Span
from .budget import Budget
from .tools import ToolRegistry
from .types import RunResult, StopReason, ToolOutcome

FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Paradas que impone el presupuesto: disparan el hook on_limit.
LIMIT_STOPS = frozenset({StopReason.MAX_ITERATIONS, StopReason.BUDGET, StopReason.TIMEOUT, StopReason.TRUNCATED})


@dataclass(frozen=True)
class AgentConfig:
    """Configuración estable de un agente. Todo lo que va aquí forma el prefijo cacheable."""

    name: str
    model: str
    system: str
    effort: str = "medium"
    max_tokens: int = 16_000
    fallbacks: bool = True
    cache_system: bool = True
    output_format: dict[str, Any] | None = None  # salida estructurada (output_config.format)


def _block_to_dict(block: Any) -> Any:
    to_dict = getattr(block, "to_dict", None)
    return to_dict() if callable(to_dict) else block


def _text_of(content: list[Any]) -> str:
    return "\n".join(b.text for b in content if getattr(b, "type", None) == "text").strip()


class AgentRunner:
    def __init__(
        self,
        client: Any,
        config: AgentConfig,
        registry: ToolRegistry,
        budget: Budget,
        span: Span,
        hooks: HookBus | None = None,
    ) -> None:
        self.client = client
        self.config = config
        self.registry = registry
        self.budget = budget
        self.span = span
        self.hooks = hooks or HookBus()

    def _request_params(self, messages: list[Any]) -> dict[str, Any]:
        cfg = self.config
        system: Any = cfg.system
        if cfg.cache_system:
            system = [{"type": "text", "text": cfg.system, "cache_control": {"type": "ephemeral"}}]
        params: dict[str, Any] = {
            "model": cfg.model,
            "max_tokens": cfg.max_tokens,
            "system": system,
            "messages": messages,
            "output_config": {"effort": cfg.effort},
        }
        if cfg.output_format is not None:
            params["output_config"]["format"] = cfg.output_format
        tools = self.registry.definitions()
        if tools:
            params["tools"] = tools
        if cfg.fallbacks:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params

    async def _call_model(self, messages: list[Any]) -> Any:
        call = self.client.beta.messages.create(**self._request_params(messages))
        remaining = self.budget.remaining_seconds()
        if remaining is None:
            return await call
        return await asyncio.wait_for(call, timeout=remaining)

    async def _run_tool(self, block: Any) -> ToolOutcome:
        self.span.emit("tool_call", tool_use_id=block.id, name=block.name, input=block.input)
        agent = self.config.name
        pre = self.hooks.run(
            HookPoint.PRE_TOOL_USE, block.input, agent=agent, span=self.span, tool=block.name, subject=block.name
        )
        if pre.denied is not None:
            # La llamada no se ejecuta ni consume presupuesto; el modelo recibe el motivo.
            outcome = ToolOutcome(
                block.id, f"Error: bloqueado por la política '{pre.rule}': {pre.denied.reason}", is_error=True
            )
        elif not self.budget.try_consume_tool_call():
            outcome = ToolOutcome(
                block.id,
                "Error: límite de llamadas a herramientas alcanzado. "
                "Concluye con la información que ya tienes.",
                is_error=True,
            )
        else:
            outcome = await self.registry.execute(
                block.id, block.name, pre.value, max_seconds=self.budget.remaining_seconds()
            )
            if not outcome.is_error:
                post = self.hooks.run(
                    HookPoint.POST_TOOL_USE, outcome.content, agent=agent, span=self.span, tool=block.name
                )
                if post.denied is not None:
                    outcome = ToolOutcome(
                        block.id, f"Error: resultado bloqueado por la política '{post.rule}': {post.denied.reason}", True
                    )
                else:
                    outcome = ToolOutcome(block.id, post.value)
        self.span.emit(
            "tool_result",
            tool_use_id=block.id,
            name=block.name,
            is_error=outcome.is_error,
            chars=len(outcome.content),
        )
        return outcome

    def _finish(self, stop: StopReason, messages: list[Any], last_text: str, detail: str | None = None) -> RunResult:
        if stop in LIMIT_STOPS:
            self.hooks.run(
                HookPoint.ON_LIMIT,
                stop.value,
                agent=self.config.name,
                span=self.span,
                iterations=self.budget.iterations,
                tool_calls=self.budget.tool_calls,
            )
        result = RunResult(
            stop=stop,
            final_text=last_text,
            iterations=self.budget.iterations,
            tool_calls=self.budget.tool_calls,
            usage=self.budget.usage,
            messages=messages,
            detail=detail,
        )
        self.span.emit(
            "agent_end",
            stop=stop.value,
            iterations=result.iterations,
            tool_calls=result.tool_calls,
            usage=result.usage.as_dict(),
            elapsed_s=round(self.budget.elapsed, 3),
            detail=detail,
        )
        return result

    async def run(self, user_content: str | list[Any], messages: list[Any] | None = None) -> RunResult:
        """Ejecuta el ciclo hasta que el modelo termina o la aplicación lo corta.

        `messages` permite continuar un historial existente (fase 6: reanudación).
        El historial es append-only: los bloques de la respuesta se devuelven tal cual.
        """
        messages = list(messages or [])
        messages.append({"role": "user", "content": user_content})
        self.budget.start()
        self.span.emit("agent_start", model=self.config.model, effort=self.config.effort, tools=self.registry.names())
        last_text = ""

        while True:
            stop = self.budget.check_before_model_call()
            if stop is not None:
                return self._finish(stop, messages, last_text)

            try:
                response = await self._call_model(messages)
            except TimeoutError:
                return self._finish(StopReason.TIMEOUT, messages, last_text)
            except anthropic.APIError as exc:
                self.span.emit("model_error", error=type(exc).__name__, message=str(exc))
                return self._finish(StopReason.ERROR, messages, last_text, detail=str(exc))

            cost = self.budget.record_model_call(self.config.model, response.usage)
            content = list(response.content)
            messages.append({"role": "assistant", "content": content})
            text = _text_of(content)
            if text:
                last_text = text
            self.span.emit(
                "model_call",
                iteration=self.budget.iterations,
                stop_reason=response.stop_reason,
                served_by=getattr(response, "model", self.config.model),
                input_tokens=getattr(response.usage, "input_tokens", 0),
                output_tokens=getattr(response.usage, "output_tokens", 0),
                cache_read_input_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
                cost_usd=round(cost, 6),
                content=[_block_to_dict(b) for b in content],
            )

            match response.stop_reason:
                case "refusal":
                    details = getattr(response, "stop_details", None)
                    category = getattr(details, "category", None) if details else None
                    return self._finish(StopReason.REFUSED, messages, last_text, detail=category)
                case "max_tokens":
                    return self._finish(StopReason.TRUNCATED, messages, last_text)
                case "pause_turn":
                    continue
                case "tool_use":
                    pass
                case _:
                    return self._finish(StopReason.DONE, messages, last_text)

            tool_uses = [b for b in content if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                return self._finish(StopReason.DONE, messages, last_text)
            # Todas las herramientas de un turno en paralelo y todos los resultados en un solo mensaje.
            outcomes = await asyncio.gather(*(self._run_tool(b) for b in tool_uses))
            messages.append({"role": "user", "content": [o.to_block() for o in outcomes]})
