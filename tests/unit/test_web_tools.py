import httpx2 as httpx
import pytest

from mars.core import ToolRegistry
from mars.tools import SearchHit, StaticSearchBackend, make_fetch_tool, make_search_tool
from mars.tools.fetch import FetchInput, fetch_url, html_to_text, validate_url

HTML = """<!doctype html><html><head><title> Página  de prueba </title>
<style>.x{color:red}</style><script>alert('no')</script></head>
<body><h1>Encabezado</h1><p>Primer   párrafo.</p><p>Segundo &amp; último.</p></body></html>"""


def test_html_to_text_drops_scripts_and_styles():
    title, body = html_to_text(HTML)
    assert title == "Página de prueba"
    assert body.splitlines() == ["Encabezado", "Primer párrafo.", "Segundo & último."]
    assert "alert" not in body and "color" not in body


@pytest.mark.parametrize("url", ["ftp://x.org/a", "file:///etc/passwd", "/relativa", "javascript:alert(1)"])
def test_validate_url_rejects_non_http(url):
    with pytest.raises(ValueError):
        validate_url(url)


async def test_fetch_url_with_mock_transport():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=HTML)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        out = await fetch_url(FetchInput(url="https://ejemplo.org/a"), client=client)
    assert out.startswith("URL: https://ejemplo.org/a\nTítulo: Página de prueba")
    assert "Primer párrafo." in out


async def test_fetch_tool_rejects_bad_scheme_as_error_result():
    out = await ToolRegistry([make_fetch_tool()]).execute("t1", "fetch_url", {"url": "file:///etc/passwd"})
    assert out.is_error and "http(s)" in out.content


async def test_search_tool_formats_hits():
    backend = StaticSearchBackend({"agentes": [SearchHit("Agentes", "https://a.org", "Sobre agentes.")]})
    reg = ToolRegistry([make_search_tool(backend)])
    out = await reg.execute("t1", "search", {"query": "qué son los agentes"})
    assert "[1] Agentes\nURL: https://a.org" in out.content
    empty = await reg.execute("t2", "search", {"query": "otra cosa"})
    assert empty.content == "Sin resultados."


async def test_search_tool_rejects_too_short_query():
    reg = ToolRegistry([make_search_tool(StaticSearchBackend({}))])
    out = await reg.execute("t1", "search", {"query": "a"})
    assert out.is_error
