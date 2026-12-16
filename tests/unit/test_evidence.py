from mars.agents import DiscardedFinding, EvidenceStore, Finding
from mars.agents.contracts import FindingInput
from mars.agents.evidence import normalize

PAGE = "El sistema usa un coordinador.\nLos subagentes   trabajan en paralelo y de forma aislada."


def item(evidence_id="E1", quote="los subagentes trabajan en paralelo", claim="Trabajan en paralelo."):
    return FindingInput(claim=claim, evidence_id=evidence_id, quote=quote, confidence="high")


def test_normalize_collapses_whitespace_quotes_and_case():
    assert normalize("  Hola\n\t“Mundo”  ") == 'hola "mundo"'


def test_ids_are_sequential_and_hash_recorded():
    store = EvidenceStore()
    a = store.add("T1", "https://a.org", "texto a")
    b = store.add("T2", "https://b.org", "texto b")
    assert (a.id, b.id) == ("E1", "E2")
    assert len(a.content_hash) == 64 and store.get("E2") is b


def test_valid_finding_gets_app_assigned_id():
    store = EvidenceStore()
    store.add("T1", "https://a.org", PAGE)
    result = store.validate("T1", item())
    assert isinstance(result, Finding)
    assert (result.id, result.url, result.evidence_id) == ("F1", "https://a.org", "E1")


def test_quote_must_be_literal():
    store = EvidenceStore()
    store.add("T1", "https://a.org", PAGE)
    result = store.validate("T1", item(quote="los subagentes trabajan en serie"))
    assert isinstance(result, DiscardedFinding) and "no aparece literalmente" in result.reason


def test_unknown_evidence_is_rejected():
    result = EvidenceStore().validate("T1", item(evidence_id="E99"))
    assert isinstance(result, DiscardedFinding) and "no existe" in result.reason


def test_cannot_cite_evidence_of_another_task():
    store = EvidenceStore()
    store.add("T1", "https://a.org", PAGE)
    result = store.validate("T2", item())
    assert isinstance(result, DiscardedFinding) and "no es de esta tarea" in result.reason


def test_too_short_quote_is_rejected():
    store = EvidenceStore()
    store.add("T1", "https://a.org", PAGE)
    result = store.validate("T1", item(quote="sistema"))
    assert isinstance(result, DiscardedFinding) and "demasiado corta" in result.reason


def test_discarded_findings_do_not_consume_ids():
    store = EvidenceStore()
    store.add("T1", "https://a.org", PAGE)
    store.validate("T1", item(evidence_id="E9"))
    assert store.validate("T1", item()).id == "F1"
