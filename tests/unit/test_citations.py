"""CitationVerifier: frases sin respaldo, citas inválidas y limpieza."""

from __future__ import annotations

from mars.guardrails import CitationVerifier

V = CitationVerifier(min_claim_chars=30)
IDS = ["F1", "F2"]


def test_fully_cited_report_is_ok():
    text = "El trabajo se reparte entre subagentes especializados [F1]. El paralelismo reduce la latencia total [F2]."
    check = V.check(text, IDS)
    assert check.ok and check.supported == 2


def test_unsupported_claim_is_flagged():
    text = "El trabajo se reparte entre subagentes [F1]. Además, el sistema escala a mil agentes sin coste."
    check = V.check(text, IDS)
    assert not check.ok
    assert check.unsupported == ["Además, el sistema escala a mil agentes sin coste."]


def test_invalid_citation_does_not_support_a_claim():
    check = V.check("El sistema escala a mil agentes sin coste adicional [F9].", IDS)
    assert check.invalid_ids == ["F9"] and len(check.unsupported) == 1


def test_grouped_citations_and_citation_after_period():
    text = "El trabajo se reparte entre subagentes especializados [F1, F9]. El paralelismo reduce la latencia total. [F2]"
    check = V.check(text, IDS)
    assert check.unsupported == [] and check.invalid_ids == ["F9"]


def test_headings_short_sentences_and_uncovered_section_are_exempt():
    text = "\n".join(
        [
            "# Informe sobre sistemas multiagente",
            "Resumen breve.",
            "El trabajo se reparte entre subagentes especializados [F1].",
            "",
            "## Aspectos sin cubrir",
            "- No se encontraron fuentes sobre el coste real de operar el sistema.",
        ]
    )
    assert V.check(text, IDS).ok


def test_section_after_uncovered_is_checked_again():
    text = "## Aspectos sin cubrir\n- Nada sobre costes en las fuentes consultadas.\n## Conclusión\nEl sistema es claramente superior a todas las alternativas."
    assert len(V.check(text, IDS).unsupported) == 1


def test_clean_removes_unsupported_and_invalid_citations_only():
    text = "\n".join(
        [
            "# Informe",
            "- El trabajo se reparte entre subagentes [F1, F9]. Además, escala a mil agentes sin coste alguno.",
            "- El sistema es mágico y resuelve cualquier pregunta posible.",
            "El paralelismo reduce la latencia total [F2].",
        ]
    )
    cleaned = V.clean(text, IDS)
    assert cleaned.splitlines() == [
        "# Informe",
        "- El trabajo se reparte entre subagentes [F1].",
        "El paralelismo reduce la latencia total [F2].",
    ]
    assert V.check(cleaned, IDS).ok


def test_clean_is_identity_on_valid_report():
    text = "# Informe\n\nEl trabajo se reparte entre subagentes especializados [F1]."
    assert V.clean(text, IDS) == text


def test_feedback_lists_problems():
    check = V.check("El sistema escala a mil agentes sin coste adicional [F9].", IDS)
    feedback = check.feedback()
    assert "F9" in feedback and "mil agentes" in feedback and "eliminará" in feedback
