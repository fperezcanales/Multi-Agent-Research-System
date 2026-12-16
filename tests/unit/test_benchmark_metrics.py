from pathlib import Path

import pytest

from mars.agents import Aspect, Finding, ResearchPlan, SubagentResult, TaskSpec
from mars.core import StopReason
from mars.execution.benchmark import (
    BenchmarkReport,
    ModeMetrics,
    QuestionResult,
    compare,
    covered_aspects,
    jaccard,
    load_questions,
)

ROOT = Path(__file__).resolve().parents[2]

PLAN = ResearchPlan(
    aspects=[Aspect(id="A1", description="a"), Aspect(id="A2", description="b"), Aspect(id="A3", description="c")],
    tasks=[
        TaskSpec(id="T1", objective="x", aspects=["A1", "A2"]),
        TaskSpec(id="T2", objective="y", aspects=["A3"]),
    ],
)


def finding(task_id, url="https://a.org"):
    return Finding("F1", task_id, "c", "E1", url, "q", "high")


def metrics(mode, wall, aspects, urls, findings=2, cost=0.01):
    return ModeMetrics(
        mode=mode,
        wall_s=wall,
        sum_task_s=wall,
        max_task_s=wall,
        task_elapsed_s={},
        input_tokens=0,
        output_tokens=0,
        cache_read_input_tokens=0,
        cost_usd=cost,
        findings=findings,
        discarded=0,
        failed_tasks=[],
        aspects_covered=aspects,
        urls=urls,
    )


def test_covered_aspects_follow_tasks_with_findings():
    results = [
        SubagentResult("T1", StopReason.DONE, findings=[finding("T1")]),
        SubagentResult("T2", StopReason.DONE),
    ]
    assert covered_aspects(PLAN, results) == ["A1", "A2"]


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [({"x"}, {"x"}, 1.0), ({"x"}, {"y"}, 0.0), ({"x", "y"}, {"y", "z"}, 1 / 3), (set(), set(), 1.0)],
)
def test_jaccard(a, b, expected):
    assert jaccard(a, b) == pytest.approx(expected)


def test_compare_modes():
    seq = metrics("sequential", 10.0, ["A1", "A2"], ["u1", "u2"], findings=3)
    par = metrics("parallel", 4.0, ["A1", "A2"], ["u2", "u3"], findings=4)
    c = compare(seq, par)
    assert c.speedup == 2.5 and c.same_aspects is True
    assert c.url_jaccard == pytest.approx(1 / 3, abs=1e-3)
    assert c.findings_delta == 1


def test_report_summary_and_markdown():
    seq = metrics("sequential", 10.0, ["A1"], ["u1"])
    par = metrics("parallel", 5.0, ["A1"], ["u1"])
    report = BenchmarkReport(
        [QuestionResult("q01", "¿?", {}, ["sequential", "parallel"], {"sequential": seq, "parallel": par}, compare(seq, par))]
    )
    s = report.summary()
    assert s["median_speedup"] == 2.0 and s["same_aspects_rate"] == 1.0
    assert s["sequential"]["median_wall_s"] == 10.0 and s["parallel"]["total_findings"] == 2
    md = report.to_markdown()
    assert "| q01 | 10.0 | 5.0 | 2.00x | sí | 1.00 | 2/2 |" in md
    assert '"median_speedup": 2.0' in report.to_json()


def test_repository_question_set_loads():
    questions = load_questions(ROOT / "bench" / "questions.toml")
    assert len(questions) == 10
    assert len({q.id for q in questions}) == 10


def test_duplicate_question_ids_rejected(tmp_path):
    path = tmp_path / "q.toml"
    path.write_text('[[questions]]\nid="a"\ntext="x"\n[[questions]]\nid="a"\ntext="y"\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(path)
