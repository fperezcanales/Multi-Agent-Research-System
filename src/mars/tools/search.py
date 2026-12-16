"""Herramienta search con backend enchufable.

El proveedor de búsqueda es una decisión abierta del diseño. La herramienta
depende solo del protocolo SearchBackend; StaticSearchBackend sirve para
pruebas y demostraciones sin red.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import Field

from ..core.tools import Tool, ToolInput


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str


class SearchBackend(Protocol):
    async def search(self, query: str, max_results: int) -> list[SearchHit]: ...


class SearchInput(ToolInput):
    # Sin minLength/maxLength en el esquema: con strict=True se mantiene el esquema simple
    # y la longitud la comprueba el handler.
    query: str = Field(description="Consulta de búsqueda concreta, de 2 a 300 caracteres.")


@dataclass
class StaticSearchBackend:
    """Devuelve resultados fijos cuya consulta contiene alguna palabra clave."""

    results: dict[str, list[SearchHit]]

    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        q = query.lower()
        hits = [hit for key, items in self.results.items() if key.lower() in q for hit in items]
        return hits[:max_results]


def format_hits(hits: list[SearchHit]) -> str:
    if not hits:
        return "Sin resultados."
    return "\n\n".join(
        f"[{i}] {hit.title}\nURL: {hit.url}\n{hit.snippet}" for i, hit in enumerate(hits, 1)
    )


def make_search_tool(backend: SearchBackend, max_results: int = 5) -> Tool:
    async def handler(args: SearchInput) -> str:
        if not 2 <= len(args.query.strip()) <= 300:
            raise ValueError("la consulta debe tener entre 2 y 300 caracteres")
        return format_hits(await backend.search(args.query, max_results))

    return Tool(
        name="search",
        description=(
            "Busca en la web y devuelve títulos, URLs y fragmentos. Los fragmentos no "
            "bastan para citar: lee la fuente con fetch_url antes de usarla."
        ),
        input_model=SearchInput,
        handler=handler,
        timeout_seconds=20.0,
    )
