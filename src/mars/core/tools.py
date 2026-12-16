"""Registro de herramientas: declaración con esquema estricto, validación y ejecución.

Garantía: una llamada a herramienta nunca rompe el ciclo. Herramienta
desconocida, argumentos inválidos, excepción o timeout vuelven al modelo como
tool_result con is_error=True, para que sea él quien decida cómo seguir.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from .types import ToolOutcome

ToolHandler = Callable[[Any], Awaitable[str]]


class ToolInput(BaseModel):
    """Base de los modelos de entrada: rechaza campos no declarados."""

    model_config = {"extra": "forbid"}


def _strip_titles(schema: Any) -> Any:
    """Quita los 'title' que Pydantic añade: no aportan nada al modelo."""
    if isinstance(schema, dict):
        out: dict[str, Any] = {}
        for k, v in schema.items():
            if k == "properties" and isinstance(v, dict):
                # Las claves de 'properties' son nombres de campo: un campo puede llamarse 'title'.
                out[k] = {name: _strip_titles(sub) for name, sub in v.items()}
            elif k != "title":
                out[k] = _strip_titles(v)
        return out
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema


def _inline_refs(schema: Any, defs: dict[str, Any]) -> Any:
    """Sustituye cada $ref por su definición y cierra cada objeto con additionalProperties: false."""
    if isinstance(schema, list):
        return [_inline_refs(v, defs) for v in schema]
    if not isinstance(schema, dict):
        return schema
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        return _inline_refs(defs[name], defs)
    out = {k: _inline_refs(v, defs) for k, v in schema.items() if k != "$defs"}
    if out.get("type") == "object":
        out["additionalProperties"] = False
    return out


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Esquema JSON autocontenido y cerrado para strict=True."""
    raw = model.model_json_schema()
    return _strip_titles(_inline_refs(raw, raw.get("$defs", {})))


@dataclass(frozen=True)
class Tool:
    """Una herramienta de cliente: nombre, descripción, modelo de entrada y handler."""

    name: str
    description: str
    input_model: type[BaseModel]
    handler: ToolHandler
    timeout_seconds: float = 30.0
    max_result_chars: int = 20_000

    def definition(self) -> dict[str, Any]:
        """Definición para el parámetro `tools` de la API, con strict=True."""
        schema = strict_schema(self.input_model)
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": schema,
            "strict": True,
        }


class ToolRegistry:
    """Conjunto de herramientas disponibles. Cada agente recibe un subconjunto."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Herramienta duplicada: {tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def subset(self, names: Iterable[str]) -> ToolRegistry:
        """Registro con solo las herramientas indicadas (aislamiento por agente)."""
        names = list(names)
        missing = [n for n in names if n not in self._tools]
        if missing:
            raise KeyError(f"Herramientas no registradas: {missing}")
        return ToolRegistry(self._tools[n] for n in names)

    def definitions(self) -> list[dict[str, Any]]:
        """Definiciones en orden estable (por nombre) para no invalidar la caché."""
        return [self._tools[name].definition() for name in self.names()]

    async def execute(
        self, tool_use_id: str, name: str, raw_input: Any, *, max_seconds: float | None = None
    ) -> ToolOutcome:
        tool = self._tools.get(name)
        if tool is None:
            return ToolOutcome(tool_use_id, f"Error: herramienta desconocida '{name}'.", True)

        try:
            parsed = tool.input_model.model_validate(raw_input)
        except ValidationError as exc:
            errors = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
            )
            return ToolOutcome(tool_use_id, f"Error: argumentos inválidos para '{name}': {errors}", True)

        timeout = tool.timeout_seconds
        if max_seconds is not None:
            timeout = min(timeout, max_seconds)

        try:
            content = await asyncio.wait_for(tool.handler(parsed), timeout=timeout)
        except TimeoutError:
            return ToolOutcome(tool_use_id, f"Error: '{name}' superó el tiempo máximo ({timeout:.0f} s).", True)
        except Exception as exc:  # noqa: BLE001 - cualquier fallo vuelve al modelo como error
            return ToolOutcome(tool_use_id, f"Error en '{name}': {type(exc).__name__}: {exc}", True)

        if len(content) > tool.max_result_chars:
            content = content[: tool.max_result_chars] + "\n[... resultado truncado por la aplicación]"
        return ToolOutcome(tool_use_id, content)
