"""Conector a una API de datos (GET + JSON) con credenciales que el modelo nunca ve.

- La URL base, el token y los parámetros fijos (p. ej. el id de empresa) vienen
  de la configuración y de variables de entorno, no del modelo.
- Cada endpoint es una herramienta tipada con esquema estricto: el modelo elige
  solo los parámetros declarados, dentro de sus rangos.
- El token va en la cabecera Authorization de cada petición; no aparece en la
  URL guardada como evidencia, ni en el historial, ni en la traza.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlencode

import httpx2 as httpx
from pydantic import BaseModel, Field, create_model

from ..core.tools import ToolInput
from .compute import records_of

ParamType = Literal["int", "str", "float", "bool"]
PY_TYPES: dict[str, type] = {"int": int, "str": str, "float": float, "bool": bool}
USER_AGENT = "mars-research-agent/0.1"


class ParamSpec(BaseModel):
    name: str
    type: ParamType = "str"
    description: str = ""
    min: float | None = None  # solo int y float
    max: float | None = None
    choices: list[str] = []  # solo str


class EndpointSpec(BaseModel):
    tool: str  # nombre de la herramienta, p. ej. "api_gastos"
    path: str  # p. ej. "/gasto"
    description: str
    params: list[ParamSpec] = []
    records_path: str = ""  # dónde está la lista de registros en la respuesta


class DataSourceSettings(BaseModel):
    name: str
    base_url: str
    description: str = ""
    token_env: str | None = None  # variable de entorno con el token Bearer
    fixed_params: dict[str, str] = {}  # "env:VAR" se resuelve en tiempo de ejecución
    endpoints: list[EndpointSpec] = []
    timeout_seconds: float = 20.0
    max_bytes: int = 5_000_000


class DataSourceError(RuntimeError):
    """Fallo al consultar la API. El mensaje nunca incluye el token."""


@dataclass(frozen=True)
class ApiResponse:
    url: str  # sin credenciales
    records: list[dict[str, Any]]

    @property
    def text(self) -> str:
        """JSON canónico de los registros: es el texto de la evidencia y su hash."""
        return json.dumps(self.records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def resolve_env(value: str) -> str:
    if value.startswith("env:"):
        var = value[4:]
        resolved = os.environ.get(var)
        if not resolved:
            raise DataSourceError(f"falta la variable de entorno {var}")
        return resolved
    return value


def input_model(endpoint: EndpointSpec) -> type[ToolInput]:
    """Modelo de entrada estricto. Rangos y opciones se comprueban en check_params (guardrail)."""
    fields: dict[str, Any] = {
        p.name: (PY_TYPES[p.type], Field(description=p.description or p.name)) for p in endpoint.params
    }
    name = "".join(part.capitalize() for part in endpoint.tool.split("_")) + "Input"
    return create_model(name, __base__=ToolInput, **fields)


def check_params(endpoint: EndpointSpec, params: dict[str, Any]) -> str | None:
    """Motivo si algún parámetro está fuera de su rango u opciones."""
    for p in endpoint.params:
        value = params.get(p.name)
        if value is None:
            continue
        if p.min is not None and isinstance(value, int | float) and value < p.min:
            return f"{p.name}={value} es menor que {p.min:g}"
        if p.max is not None and isinstance(value, int | float) and value > p.max:
            return f"{p.name}={value} es mayor que {p.max:g}"
        if p.choices and str(value) not in p.choices:
            return f"{p.name}={value!r} no está entre {p.choices}"
    return None


class ApiConnector:
    def __init__(self, settings: DataSourceSettings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.transport = transport
        self.endpoints = {e.tool: e for e in settings.endpoints}

    def missing_env(self) -> list[str]:
        """Variables de entorno que faltan para poder consultar esta fuente (sin llamarla)."""
        names = [self.settings.token_env] if self.settings.token_env else []
        names += [v[4:] for v in self.settings.fixed_params.values() if v.startswith("env:")]
        return [n for n in names if not os.environ.get(n)]

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
        if self.settings.token_env:
            token = os.environ.get(self.settings.token_env)
            if not token:
                raise DataSourceError(f"falta la variable de entorno {self.settings.token_env} con el token")
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def url_for(self, endpoint: EndpointSpec, params: dict[str, Any]) -> str:
        # Los parámetros fijos ganan: el modelo no puede cambiar, p. ej., la empresa consultada.
        query = {**params, **{k: resolve_env(v) for k, v in self.settings.fixed_params.items()}}
        query = {k: str(v).lower() if isinstance(v, bool) else v for k, v in query.items()}
        return f"{self.settings.base_url.rstrip('/')}/{endpoint.path.lstrip('/')}?{urlencode(sorted(query.items()))}"

    async def fetch(self, tool: str, params: dict[str, Any]) -> ApiResponse:
        endpoint = self.endpoints[tool]
        url = self.url_for(endpoint, params)
        async with httpx.AsyncClient(
            transport=self.transport, timeout=self.settings.timeout_seconds, follow_redirects=False
        ) as client:
            try:
                response = await client.get(url, headers=self._headers())
            except httpx.HTTPError as exc:
                raise DataSourceError(f"no se pudo consultar {endpoint.path}: {type(exc).__name__}") from None
        if response.status_code != 200:
            raise DataSourceError(f"{endpoint.path} respondió {response.status_code}")
        if len(response.content) > self.settings.max_bytes:
            raise DataSourceError(f"la respuesta supera {self.settings.max_bytes} bytes")
        try:
            data = response.json()
        except ValueError:
            raise DataSourceError(f"{endpoint.path} no devolvió JSON") from None
        return ApiResponse(url=url, records=records_of(data, endpoint.records_path))
