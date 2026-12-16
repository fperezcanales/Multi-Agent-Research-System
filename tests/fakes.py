"""FakeClient: sustituye a AsyncAnthropic con respuestas guionizadas.

Permite forzar cualquier comportamiento del modelo (herramientas, refusal,
max_tokens, bucles infinitos, errores) sin red, sin coste y de forma reproducible.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


class Block(SimpleNamespace):
    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))


def text(t: str) -> Block:
    return Block(type="text", text=t)


def tool_use(id_: str, name: str, input_: dict[str, Any]) -> Block:
    return Block(type="tool_use", id=id_, name=name, input=input_)


def message(
    *content: Block,
    stop_reason: str = "end_turn",
    input_tokens: int = 100,
    output_tokens: int = 50,
    cache_read: int = 0,
    stop_details: Any = None,
    model: str = "claude-opus-5-5",
) -> SimpleNamespace:
    return SimpleNamespace(
        content=list(content),
        stop_reason=stop_reason,
        stop_details=stop_details,
        model=model,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=0,
        ),
    )


Responder = Callable[[dict[str, Any]], Any]


@dataclass
class FakeClient:
    """Cliente falso. `script` es una lista de respuestas o una función params -> respuesta.

    Una respuesta que sea una excepción se lanza. `delay` simula latencia del modelo.
    """

    script: list[Any] | Responder
    delay: float = 0.0
    requests: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **params: Any) -> Any:
        # Copia del estado en el momento de la llamada: el runner sigue añadiendo mensajes después.
        self.requests.append(copy.deepcopy(params))
        if self.delay:
            await asyncio.sleep(self.delay)
        if callable(self.script):
            response = self.script(params)
        else:
            if not self.script:
                raise AssertionError("FakeClient: el guion no tiene más respuestas")
            response = self.script.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response
