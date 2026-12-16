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


# Palabra clave que encamina las tareas de cada aspecto al guion de su subagente.
KEYWORDS = {"A1": "COORDINACION", "A2": "PARALELISMO", "A3": "IMPOSIBLE"}

ROLES = {
    "coordinator": "Eres el coordinador",
    "planner": "Eres el planificador",
    "evaluator": "Eres el evaluador de cobertura",
    "refiner": "Eres el refinador",
}


def json_after_header(content: str) -> Any:
    """El evaluador y el refinador reciben una línea de cabecera seguida de JSON."""
    return json.loads(content.split("\n", 1)[1])


def honest_evaluator(messages):
    """Juez falso razonable: covered si algún hallazgo viene de una tarea que cubre el aspecto."""
    data = json_after_header(messages[0]["content"])
    verdicts = []
    for aspect in data["aspects"]:
        ids = [f["id"] for f in data["findings"] if aspect["id"] in f["task_aspects"]]
        status = "covered" if ids else "missing"
        verdicts.append({"aspect_id": aspect["id"], "status": status, "finding_ids": ids, "note": "" if ids else "sin fuentes"})
    return message(text(json.dumps({"verdicts": verdicts})))


def gap_refiner(messages):
    """Refinador falso: una tarea por hueco, dirigida al subagente de ese aspecto."""
    gaps = json_after_header(messages[0]["content"])
    plan = {
        "aspects": [{"id": g["id"], "description": g["description"]} for g in gaps],
        "tasks": [
            {"id": f"T{i}", "objective": f"Refinamiento {KEYWORDS[g['id']]}: {g['note']}", "aspects": [g["id"]]}
            for i, g in enumerate(gaps, 1)
        ],
    }
    return message(text(json.dumps(plan)))


def finds_nothing(messages):
    """Subagente que no encuentra fuentes y termina sin hallazgos."""
    return message(text("No encontré fuentes para este encargo."))


class World:
    """Encamina cada petición al guion del coordinador, planificador, evaluador, refinador o subagente."""

    def __init__(
        self,
        coordinator: Behavior = coordinator_default,
        subagents: dict[str, Behavior] | None = None,
        planner: Behavior | None = None,
        evaluator: Behavior = honest_evaluator,
        refiner: Behavior = gap_refiner,
        delay: float = 0.0,
    ):
        self.coordinator = coordinator
        self.planner = planner or (lambda messages: message(text(json.dumps(PLAN))))
        self.evaluator = evaluator
        self.refiner = refiner
        self.subagents = subagents or {
            "COORDINACION": researcher("https://a.org/coord", "Los coordinadores reparten el trabajo entre subagentes"),
            "PARALELISMO": researcher("https://b.org/par", "La ejecución en paralelo reduce la latencia total"),
        }
        self.client = FakeClient(self, delay=delay)

    def __call__(self, params: dict[str, Any]) -> Any:
        system = params["system"][0]["text"]
        messages = params["messages"]
        for role, prefix in ROLES.items():
            if system.startswith(prefix):
                return getattr(self, role)(messages)
        brief = messages[0]["content"]
        for key, behavior in self.subagents.items():
            if key in brief:
                result = behavior(messages)
                if isinstance(result, BaseException):
                    raise result
                return result
        raise AssertionError(f"subagente sin guion: {brief!r}")

    def requests_of(self, who: str) -> list[dict[str, Any]]:
        if who in ROLES:
            return [r for r in self.client.requests if r["system"][0]["text"].startswith(ROLES[who])]
        return [r for r in self.client.requests if who in str(r["messages"][0]["content"])]
