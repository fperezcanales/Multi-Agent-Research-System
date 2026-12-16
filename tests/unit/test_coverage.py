import pytest

from mars.agents import Aspect, Finding, PlanError, ResearchPlan, TaskSpec
from mars.agents.contracts import renumber_tasks, validate_refinement
from mars.agents.coordinator import ResearchReport
from mars.core import StopReason
from mars.evaluation import AspectVerdict, CoverageReport, fallback_report, sanitize, score_of

ASPECTS = [Aspect(id="A1", description="uno"), Aspect(id="A2", description="dos"), Aspect(id="A3", description="tres")]
FINDINGS = [Finding("F1", "T1", "c", "E1", "u", "q", "high"), Finding("F2", "T2", "c", "E2", "u", "q", "high")]


def verdict(aspect_id, status, ids=(), note=""):
    return AspectVerdict(aspect_id=aspect_id, status=status, finding_ids=list(ids), note=note)


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        (["covered", "covered"], 1.0),
        (["covered", "partial"], 0.75),
        (["partial", "missing"], 0.25),
        (["missing"], 0.0),
        ([], 0.0),
    ],
)
def test_score(statuses, expected):
    assert score_of(statuses) == expected


def test_sanitize_keeps_valid_verdicts():
    report = sanitize(
        1, ASPECTS, FINDINGS, [verdict("A1", "covered", ["F1"]), verdict("A2", "partial", ["F2"], "falta X"), verdict("A3", "missing")]
    )
    assert [a.status for a in report.aspects] == ["covered", "partial", "missing"]
    assert report.score == pytest.approx(0.5)
    assert [a.aspect_id for a in report.gaps] == ["A2", "A3"]
    assert report.adjustments == []
    assert report.source == "evaluator"


def test_covered_without_valid_findings_is_downgraded():
    report = sanitize(1, ASPECTS[:2], FINDINGS, [verdict("A1", "covered", ["F99"]), verdict("A2", "partial", [])])
    assert [a.status for a in report.aspects] == ["missing", "missing"]
    assert report.score == 0.0
    assert any("F99" in adj for adj in report.adjustments)
    assert any("baja a missing" in adj for adj in report.adjustments)


def test_missing_unknown_and_duplicate_verdicts():
    report = sanitize(
        1,
        ASPECTS[:2],
        FINDINGS,
        [verdict("A1", "covered", ["F1"]), verdict("A1", "missing"), verdict("A9", "covered", ["F1"])],
    )
    assert [a.status for a in report.aspects] == ["covered", "missing"]
    assert any("duplicado" in a for a in report.adjustments)
    assert any("A9" in a for a in report.adjustments)
    assert any("A2 sin veredicto" in a for a in report.adjustments)


def test_fallback_never_claims_covered():
    report = fallback_report(1, ASPECTS, FINDINGS, {"T1": ["A1"], "T2": ["A2", "A3"]}, "rechazo")
    assert [a.status for a in report.aspects] == ["partial", "partial", "partial"]
    assert report.source == "fallback" and report.score == 0.5
    empty = fallback_report(1, ASPECTS, [], {"T1": ["A1"]}, "rechazo")
    assert {a.status for a in empty.aspects} == {"missing"}


def refinement(aspects, tasks):
    return ResearchPlan(
        aspects=[Aspect(id=a, description=a) for a in aspects],
        tasks=[TaskSpec(id=t, objective="o", aspects=list(a)) for t, a in tasks],
    )


def test_valid_refinement_allows_a_single_task():
    validate_refinement(refinement(["A2", "A3"], [("T1", ["A2", "A3"])]), ["A2", "A3"], max_tasks=6)


@pytest.mark.parametrize(
    ("plan", "fragment"),
    [
        (refinement(["A2"], [("T1", ["A2"])]), "exactamente los huecos"),
        (refinement(["A1", "A2", "A3"], [("T1", ["A1"]), ("T2", ["A2", "A3"])]), "no son huecos"),
        (refinement(["A2", "A3"], [("T1", ["A2"])]), "aspectos sin ninguna tarea"),
    ],
)
def test_invalid_refinements(plan, fragment):
    with pytest.raises(PlanError, match=fragment):
        validate_refinement(plan, ["A2", "A3"], max_tasks=6)


def test_renumber_tasks_makes_ids_unique_per_round():
    plan = renumber_tasks(refinement(["A2"], [("T1", ["A2"]), ("T2", ["A2"])]), 3)
    assert [t.id for t in plan.tasks] == ["R3.T1", "R3.T2"]


def test_full_text_appends_uncovered_section_generated_by_the_app():
    final = sanitize(2, ASPECTS[:2], FINDINGS, [verdict("A1", "covered", ["F1"]), verdict("A2", "missing")])
    report = ResearchReport("q", "Informe [F1].", StopReason.DONE, "t", plans=[None, None], coverage=[final])
    text = report.full_text()
    assert text.startswith("Informe [F1].")
    assert "cobertura 50% tras 2 ronda(s)" in text
    assert "- A2 (missing): dos" in text
    assert report.uncovered == [("A2", "dos", "missing")]


def test_full_text_unchanged_when_everything_is_covered():
    final = CoverageReport(1, 1.0, [], "evaluator")
    report = ResearchReport("q", "Informe.", StopReason.DONE, "t", coverage=[final])
    assert report.full_text() == "Informe."
