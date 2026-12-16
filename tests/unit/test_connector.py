"""Conector: credenciales solo en la cabecera, parámetros fijos, errores sin filtrar el token."""

from __future__ import annotations

import httpx2 as httpx
import pytest

from mars.core.tools import strict_schema
from mars.datasources import ApiConnector, DataSourceError, DataSourceSettings, check_params, input_model

TOKEN = "token-secreto-de-prueba-123"


def settings(**kw):
    base = {
        "name": "restaurante",
        "base_url": "https://api.ejemplo.test/",
        "token_env": "MARS_TEST_TOKEN",
        "fixed_params": {"empresaUid": "env:MARS_TEST_EMPRESA"},
        "endpoints": [
            {
                "tool": "api_gastos",
                "path": "/gasto",
                "description": "Gastos de un año.",
                "params": [{"name": "year", "type": "int", "min": 2000, "max": 2100}],
            }
        ],
    }
    return DataSourceSettings.model_validate(base | kw)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("MARS_TEST_TOKEN", TOKEN)
    monkeypatch.setenv("MARS_TEST_EMPRESA", "empresa-1")


def connector(handler, **kw):
    return ApiConnector(settings(**kw), transport=httpx.MockTransport(handler))


async def test_token_goes_only_in_the_authorization_header():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["authorization"]
        seen["url"] = str(request.url)
        return httpx.Response(200, json=[{"monto": 1}])

    response = await connector(handler).fetch("api_gastos", {"year": 2026})
    assert seen["auth"] == f"Bearer {TOKEN}"
    assert TOKEN not in seen["url"] and TOKEN not in response.url and TOKEN not in response.text
    assert response.url == "https://api.ejemplo.test/gasto?empresaUid=empresa-1&year=2026"


async def test_fixed_params_override_model_params():
    def handler(request):
        return httpx.Response(200, json=[{"empresa": request.url.params["empresaUid"]}])

    response = await connector(handler).fetch("api_gastos", {"year": 2026, "empresaUid": "otra-empresa"})
    assert response.records == [{"empresa": "empresa-1"}]


async def test_missing_token_fails_without_calling(monkeypatch):
    monkeypatch.delenv("MARS_TEST_TOKEN")
    calls = []
    with pytest.raises(DataSourceError, match="MARS_TEST_TOKEN"):
        await connector(lambda r: calls.append(r) or httpx.Response(200, json=[])).fetch("api_gastos", {"year": 2026})
    assert calls == []


@pytest.mark.parametrize(
    ("response", "match"),
    [
        (httpx.Response(401, json={"error": "token inválido"}), "401"),
        (httpx.Response(302, headers={"location": "http://169.254.169.254/"}), "302"),  # no sigue redirecciones
        (httpx.Response(200, text="<html>no</html>"), "JSON"),
        (httpx.Response(200, json={"a": [], "b": []}), "única lista"),
    ],
)
async def test_errors_are_reported_without_the_token(response, match):
    with pytest.raises(Exception, match=match) as exc:
        await connector(lambda r: response).fetch("api_gastos", {"year": 2026})
    assert TOKEN not in str(exc.value)


async def test_records_path_and_size_limit():
    payload = {"data": {"items": [{"monto": 1}, {"monto": 2}]}}
    endpoint = settings().endpoints[0].model_copy(update={"records_path": "data.items"})
    c = connector(lambda r: httpx.Response(200, json=payload), endpoints=[endpoint.model_dump()])
    assert len((await c.fetch("api_gastos", {"year": 2026})).records) == 2
    small = connector(lambda r: httpx.Response(200, json=[{"x": "y" * 100}]), max_bytes=50)
    with pytest.raises(DataSourceError, match="supera"):
        await small.fetch("api_gastos", {"year": 2026})


def test_input_model_is_strict_and_only_declares_params():
    schema = strict_schema(input_model(settings().endpoints[0]))
    assert schema["properties"] == {"year": {"description": "year", "type": "integer"}}
    assert schema["additionalProperties"] is False and schema["required"] == ["year"]


def test_check_params_ranges_and_choices():
    endpoint = settings().endpoints[0]
    assert check_params(endpoint, {"year": 2026}) is None
    assert "menor" in check_params(endpoint, {"year": 1900})
    choice = type(endpoint).model_validate(
        endpoint.model_dump() | {"params": [{"name": "tipo", "type": "str", "choices": ["fijo", "variable"]}]}
    )
    assert check_params(choice, {"tipo": "otro"}) is not None


def test_missing_env_lists_variables(monkeypatch):
    monkeypatch.delenv("MARS_TEST_EMPRESA")
    assert ApiConnector(settings()).missing_env() == ["MARS_TEST_EMPRESA"]
