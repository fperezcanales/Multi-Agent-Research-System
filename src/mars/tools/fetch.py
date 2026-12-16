"""Herramienta fetch_url: descarga una página y devuelve su texto."""

from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx2 as httpx
from pydantic import Field

from ..core.tools import Tool, ToolInput

MAX_BYTES = 2_000_000
USER_AGENT = "mars-research-agent/0.1"


class FetchInput(ToolInput):
    url: str = Field(description="URL absoluta http o https de la página a leer.")


class _TextExtractor(HTMLParser):
    """Extrae el texto visible de un HTML, sin scripts ni estilos."""

    SKIP = {"script", "style", "noscript", "template", "svg", "head"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.BLOCK:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self.BLOCK:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        lines = (" ".join(line.split()) for line in "".join(self._parts).splitlines())
        return "\n".join(line for line in lines if line)


def html_to_text(html: str) -> tuple[str, str]:
    """Devuelve (título, texto) de un documento HTML."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return " ".join(parser.title.split()), parser.text()


def validate_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"solo se admiten URLs http(s) absolutas: {url!r}")
    return url


async def fetch_url(args: FetchInput, *, client: httpx.AsyncClient | None = None) -> str:
    url = validate_url(args.url)
    owns_client = client is None
    client = client or httpx.AsyncClient(
        follow_redirects=True, timeout=20.0, headers={"User-Agent": USER_AGENT}
    )
    try:
        response = await client.get(url)
        response.raise_for_status()
        body = response.content[:MAX_BYTES].decode(response.encoding or "utf-8", errors="replace")
    finally:
        if owns_client:
            await client.aclose()

    content_type = response.headers.get("content-type", "")
    if "html" in content_type or body.lstrip().lower().startswith(("<!doctype html", "<html")):
        title, text = html_to_text(body)
    else:
        title, text = "", body
    header = f"URL: {response.url}\nTítulo: {title or '(sin título)'}\n\n"
    return header + text


def make_fetch_tool() -> Tool:
    return Tool(
        name="fetch_url",
        description=(
            "Descarga una página web y devuelve su texto. Úsala para leer una fuente "
            "concreta antes de citarla. Solo URLs http(s)."
        ),
        input_model=FetchInput,
        handler=fetch_url,
        timeout_seconds=30.0,
    )
