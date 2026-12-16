"""Almacén de evidencia y validación de hallazgos.

La evidencia la crea solo la aplicación al ejecutar fetch_url o una consulta a
una fuente de datos. Un hallazgo es válido si cita evidencia que existe, que
obtuvo el mismo subagente y cuyo texto contiene literalmente la cita. Los
hallazgos calculados (add_computed) los crea la aplicación con el resultado de
una operación sobre la evidencia. En la fase 6 este almacén se persiste.
"""

from __future__ import annotations

import hashlib
import itertools
import re
import time
from collections.abc import Callable

from .contracts import DiscardedFinding, Evidence, Finding, FindingInput

MIN_QUOTE_CHARS = 12
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Normaliza espacios, comillas tipográficas y mayúsculas para comparar citas."""
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return _WS.sub(" ", text).strip().casefold()


class EvidenceStore:
    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._items: dict[str, Evidence] = {}
        self._ev_ids = itertools.count(1)
        self._finding_ids = itertools.count(1)
        self._clock = clock

    def add(self, owner: str, url: str, text: str) -> Evidence:
        ev = Evidence(
            id=f"E{next(self._ev_ids)}",
            owner=owner,
            url=url,
            text=text,
            content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            fetched_at=self._clock(),
        )
        self._items[ev.id] = ev
        return ev

    def get(self, evidence_id: str) -> Evidence | None:
        return self._items.get(evidence_id)

    def all(self) -> list[Evidence]:
        return list(self._items.values())

    def validate(self, task_id: str, item: FindingInput) -> Finding | DiscardedFinding:
        """Convierte un hallazgo propuesto en Finding o lo descarta con un motivo."""
        ev = self.get(item.evidence_id)
        if ev is None:
            return DiscardedFinding(task_id, item.claim, f"la evidencia {item.evidence_id} no existe")
        if ev.owner != task_id:
            return DiscardedFinding(task_id, item.claim, f"la evidencia {item.evidence_id} no es de esta tarea")
        if not item.claim.strip():
            return DiscardedFinding(task_id, item.claim, "la afirmación está vacía")
        quote = normalize(item.quote)
        if len(quote) < MIN_QUOTE_CHARS:
            return DiscardedFinding(task_id, item.claim, f"la cita es demasiado corta (mínimo {MIN_QUOTE_CHARS} caracteres)")
        if quote not in normalize(ev.text):
            return DiscardedFinding(task_id, item.claim, f"la cita no aparece literalmente en {item.evidence_id}")
        return Finding(
            id=f"F{next(self._finding_ids)}",
            task_id=task_id,
            claim=item.claim.strip(),
            evidence_id=ev.id,
            url=ev.url,
            quote=item.quote.strip(),
            confidence=item.confidence,
        )

    def add_computed(self, task_id: str, evidence_id: str, claim: str, quote: str, computation: dict) -> Finding:
        """Registra un hallazgo cuyo valor calculó la aplicación. Solo lo llama la herramienta compute."""
        ev = self.get(evidence_id)
        if ev is None or ev.owner != task_id:
            raise ValueError(f"la evidencia {evidence_id} no existe o no es de la tarea {task_id}")
        return Finding(
            id=f"F{next(self._finding_ids)}",
            task_id=task_id,
            claim=claim,
            evidence_id=ev.id,
            url=ev.url,
            quote=quote,
            confidence="high",
            computation=computation,
        )
