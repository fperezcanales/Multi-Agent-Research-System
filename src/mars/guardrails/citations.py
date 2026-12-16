"""CitationVerifier: toda afirmación del informe debe citar un hallazgo validado.

Determinista y sin LLM. Divide el informe en frases y, para cada una:
- extrae las citas [F#] (también agrupadas: [F1, F3]);
- marca como inválidas las que no corresponden a un hallazgo validado;
- marca la frase como sin respaldo si es una afirmación (>= min_claim_chars)
  y no tiene ninguna cita válida.

Quedan exentos los títulos, las frases cortas y la sección "Aspectos sin
cubrir", que por definición no tiene hallazgos que citar.

clean() produce la versión que se entrega: sin frases sin respaldo y sin
citas inválidas. El coordinador antes recibe check().feedback() una vez para
que corrija él mismo el informe.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

CITATION = re.compile(r"\[\s*(F\d+(?:\s*,\s*F\d+)*)\s*\]")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
BULLET = re.compile(r"^(\s*(?:[-*+]|\d+[.)])\s+)")
UNCOVERED_HEADING = re.compile(r"sin cubrir", re.IGNORECASE)


@dataclass
class CitationCheck:
    sentences: int = 0
    supported: int = 0
    unsupported: list[str] = field(default_factory=list)
    invalid_ids: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.unsupported and not self.invalid_ids

    def feedback(self) -> str:
        lines = ["La aplicación verificó las citas del informe y encontró problemas."]
        if self.invalid_ids:
            lines.append(f"Citas a hallazgos que no existen: {', '.join(self.invalid_ids)}.")
        if self.unsupported:
            lines.append("Afirmaciones sin una cita [F#] válida:")
            lines.extend(f"- «{s}»" for s in self.unsupported)
        lines.append(
            "Reescribe el informe completo: cita cada afirmación con un hallazgo recibido o elimínala. "
            "Lo que no puedas respaldar va en la sección «Aspectos sin cubrir». "
            "Si quedan afirmaciones sin respaldo, la aplicación las eliminará."
        )
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "sentences": self.sentences,
            "supported": self.supported,
            "unsupported": len(self.unsupported),
            "invalid_ids": self.invalid_ids,
        }


def _split_sentences(line: str) -> list[str]:
    """Divide una línea en frases; una cita suelta tras el punto se une a la frase anterior."""
    parts = [p for p in SENTENCE_END.split(line) if p]
    merged: list[str] = []
    for part in parts:
        if merged and CITATION.sub("", part).strip(" .") == "":
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _is_heading(line: str) -> bool:
    s = line.strip()
    return s.startswith("#") or (s.startswith("**") and s.endswith("**")) or (s.endswith(":") and len(s) < 80)


class CitationVerifier:
    def __init__(self, min_claim_chars: int = 30) -> None:
        self.min_claim_chars = min_claim_chars

    def _walk(self, text: str, valid: set[str]):
        """Recorre el informe. Para cada línea produce (prefijo, frases, exenta)."""
        exempt_section = False
        for line in text.splitlines():
            if _is_heading(line):
                exempt_section = bool(UNCOVERED_HEADING.search(line))
                yield line, None, True
                continue
            if not line.strip() or exempt_section:
                yield line, None, True
                continue
            match = BULLET.match(line)
            prefix = match.group(1) if match else ""
            yield prefix, _split_sentences(line[len(prefix):]), False

    def _classify(self, sentence: str, valid: set[str]) -> tuple[bool, list[str], list[str]]:
        """(es afirmación sin respaldo, ids válidos, ids inválidos)."""
        ids = [i.strip() for group in CITATION.findall(sentence) for i in group.split(",")]
        good = [i for i in ids if i in valid]
        bad = [i for i in ids if i not in valid]
        claim = CITATION.sub("", sentence).strip()
        unsupported = len(claim) >= self.min_claim_chars and not good
        return unsupported, good, bad

    def check(self, text: str, finding_ids: Iterable[str]) -> CitationCheck:
        valid = set(finding_ids)
        result = CitationCheck()
        for _, sentences, exempt in self._walk(text, valid):
            if exempt:
                continue
            for sentence in sentences:
                unsupported, good, bad = self._classify(sentence, valid)
                result.sentences += 1
                for i in bad:
                    if i not in result.invalid_ids:
                        result.invalid_ids.append(i)
                if unsupported:
                    result.unsupported.append(sentence.strip())
                elif good:
                    result.supported += 1
        return result

    def clean(self, text: str, finding_ids: Iterable[str]) -> str:
        """Quita las frases sin respaldo y las citas inválidas. Lo demás queda igual."""
        valid = set(finding_ids)

        def keep_valid(match: re.Match[str]) -> str:
            ids = [i.strip() for i in match.group(1).split(",") if i.strip() in valid]
            return f"[{', '.join(ids)}]" if ids else ""

        out: list[str] = []
        for prefix, sentences, exempt in self._walk(text, valid):
            if exempt:
                out.append(prefix)
                continue
            kept = []
            for sentence in sentences:
                unsupported, _, _ = self._classify(sentence, valid)
                if not unsupported:
                    kept.append(re.sub(r"\s+([.,;:])", r"\1", CITATION.sub(keep_valid, sentence)).strip())
            body = " ".join(s for s in kept if s)
            if body:
                out.append(prefix + body)
        return "\n".join(out).strip()
