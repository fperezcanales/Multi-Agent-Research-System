"""Escenario simulado compartido: preguntas, páginas, plan y guiones de agentes."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from fakes import FakeClient, message, text, tool_use

from mars.tools.fetch import FetchInput

QUESTION = "¿Cómo se organiza un sistema multiagente de investigación? PREGUNTA-ORIGINAL"

PAGES = {
    "https://a.org/coord": "Introducción. Los coordinadores reparten el trabajo entre subagentes especializados. SECRETO-PAGINA-A",
    "https://b.org/par": "Resumen. La ejecución en paralelo reduce la latencia total del sistema. SECRETO-PAGINA-B",
}

PLAN = {
    "aspects": [
        {"id": "A1", "description": "Cómo se reparte el trabajo"},
        {"id": "A2", "description": "Efecto del paralelismo"},
    ],
    "tasks": [
        {"id": "T1", "objective": "Investiga COORDINACION: cómo reparte el trabajo un coordinador.", "aspects": ["A1"]},
        {"id": "T2", "objective": "Investiga PARALELISMO: efecto en la latencia.", "aspects": ["A2"]},
    ],
}

Behavior = Callable[[list[dict[str, Any]]], Any]


async def fake_fetch(args: FetchInput) -> str:
    return PAGES[args.url]


def evidence_id_in(messages: list[dict[str, Any]]) -> str:
    for result in messages[-1]["content"]:
        match = re.search(r"evidence_id: (E\d+)", result["content"])
        if match:
            return match.group(1)
    raise AssertionError("no hay evidence_id en el último tool_result")


def researcher(url: str, quote: str, *, cite: str | None = None) -> Behavior:
    """Subagente correcto: lee una URL, entrega un hallazgo citado y termina."""

    def step(messages):
        n = len(messages)
        if n == 1:
            return message(tool_use("s-fetch", "fetch_url", {"url": url}), stop_reason="tool_use")
        if n == 3:
            ev = cite or evidence_id_in(messages)
            finding = {"claim": quote, "evidence_id": ev, "quote": quote, "confidence": "high"}
            return message(tool_use("s-submit", "submit_findings", {"findings": [finding]}), stop_reason="tool_use")
        return message(text("Resumen del subagente."))

    return step


def coordinator_default(messages):
    if len(messages) == 1:
        return message(tool_use("c-delegate", "delegate", PLAN), stop_reason="tool_use")
    return message(text("Informe: el trabajo se reparte [F1] y el paralelismo reduce la latencia [F2]."))


class World:
    """Encamina cada petición al guion del coordinador o del subagente que la hace."""

    def __init__(
        self,
        coordinator: Behavior = coordinator_default,
        subagents: dict[str, Behavior] | None = None,
        planner: Behavior | None = None,
        delay: float = 0.0,
    ):
        self.coordinator = coordinator
        self.planner = planner or (lambda messages: message(text(json.dumps(PLAN))))
        self.subagents = subagents or {
            "COORDINACION": researcher("https://a.org/coord", "Los coordinadores reparten el trabajo entre subagentes"),
            "PARALELISMO": researcher("https://b.org/par", "La ejecución en paralelo reduce la latencia total"),
        }
        self.client = FakeClient(self, delay=delay)

    def __call__(self, params: dict[str, Any]) -> Any:
        system = params["system"][0]["text"]
        messages = params["messages"]
        if system.startswith("Eres el coordinador"):
            return self.coordinator(messages)
        if system.startswith("Eres el planificador"):
            return self.planner(messages)
        brief = messages[0]["content"]
        for key, behavior in self.subagents.items():
            if key in brief:
                result = behavior(messages)
                if isinstance(result, BaseException):
                    raise result
                return result
        raise AssertionError(f"subagente sin guion: {brief!r}")

    def requests_of(self, who: str) -> list[dict[str, Any]]:
        if who == "coordinator":
            return [r for r in self.client.requests if r["system"][0]["text"].startswith("Eres el coordinador")]
        if who == "planner":
            return [r for r in self.client.requests if r["system"][0]["text"].startswith("Eres el planificador")]
        return [r for r in self.client.requests if who in str(r["messages"][0]["content"])]
