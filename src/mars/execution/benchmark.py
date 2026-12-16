"""Benchmark secuencial vs. paralelo (fase 3).

Metodología:
- Cada pregunta se planifica una sola vez (propose_plan) y el plan se guarda;
  ambos modos ejecutan exactamente ese plan, así que la diferencia medida es
  la del modo de ejecución, no la de la planificación.
- El orden de los modos se alterna entre preguntas para repartir el efecto de
  la caché de prompts y de la latencia variable de la red.
- "Mismo resultado" se mide como el mismo conjunto de aspectos cubiertos y el
  solapamiento de fuentes (Jaccard de URLs), no como texto idéntico: los
  subagentes no son deterministas.
"""

from __future__ import annotations

import json
import statistics
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..agents.contracts import ResearchPlan, SubagentResult
from ..agents.coordinator import Coordinator, PlanRun
from ..core.types import StopReason
from .executor import Executor


@dataclass(frozen=True)
class Question:
    id: str
    text: str


def load_questions(path: Path) -> list[Question]:
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    questions = [Question(q["id"], q["text"]) for q in data.get("questions", [])]
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError(f"ids de pregunta repetidos en {path}")
    return questions


def covered_aspects(plan: ResearchPlan, results: Sequence[SubagentResult]) -> list[str]:
    """Aspectos con al menos un hallazgo válido de alguna tarea que los cubre."""
    with_findings = {r.task_id for r in results if r.findings}
    covered = {a for t in plan.tasks if t.id in with_findings for a in t.aspects}
    return [a.id for a in plan.aspects if a.id in covered]


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass
class ModeMetrics:
    mode: str
    wall_s: float
    sum_task_s: float
    max_task_s: float
    task_elapsed_s: dict[str, float]
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cost_usd: float
    findings: int
    discarded: int
    failed_tasks: list[str]
    aspects_covered: list[str]
    urls: list[str]

    @classmethod
    def from_run(cls, plan: ResearchPlan, run: PlanRun) -> ModeMetrics:
        elapsed = {r.task_id: round(r.elapsed_s, 3) for r in run.results}
        usage = run.usage
        return cls(
            mode=run.mode,
            wall_s=round(run.wall_s, 3),
            sum_task_s=round(sum(elapsed.values()), 3),
            max_task_s=max(elapsed.values(), default=0.0),
            task_elapsed_s=elapsed,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_input_tokens=usage.cache_read_input_tokens,
            cost_usd=round(usage.cost_usd, 6),
            findings=len(run.findings),
            discarded=sum(len(r.discarded) for r in run.results),
            failed_tasks=[r.task_id for r in run.results if r.stop in (StopReason.ERROR, StopReason.TIMEOUT)],
            aspects_covered=covered_aspects(plan, run.results),
            urls=sorted({f.url for f in run.findings}),
        )


@dataclass
class Comparison:
    speedup: float  # wall secuencial / wall paralelo
    same_aspects: bool
    url_jaccard: float
    findings_delta: int  # paralelo - secuencial


@dataclass
class QuestionResult:
    id: str
    question: str
    plan: dict[str, Any]
    mode_order: list[str]
    modes: dict[str, ModeMetrics]
    comparison: Comparison | None


@dataclass
class BenchmarkReport:
    results: list[QuestionResult] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        comps = [r.comparison for r in self.results if r.comparison is not None]
        out: dict[str, Any] = {"questions": len(self.results)}
        for mode in ("sequential", "parallel"):
            metrics = [r.modes[mode] for r in self.results if mode in r.modes]
            if metrics:
                out[mode] = {
                    "median_wall_s": round(statistics.median(m.wall_s for m in metrics), 3),
                    "total_cost_usd": round(sum(m.cost_usd for m in metrics), 4),
                    "total_findings": sum(m.findings for m in metrics),
                    "failed_tasks": sum(len(m.failed_tasks) for m in metrics),
                }
        if comps:
            out["median_speedup"] = round(statistics.median(c.speedup for c in comps), 2)
            out["same_aspects_rate"] = round(sum(c.same_aspects for c in comps) / len(comps), 2)
            out["median_url_jaccard"] = round(statistics.median(c.url_jaccard for c in comps), 2)
        return out

    def to_json(self) -> str:
        return json.dumps(
            {"summary": self.summary(), "results": [asdict(r) for r in self.results]},
            ensure_ascii=False,
            indent=2,
        )

    def to_markdown(self) -> str:
        lines = [
            "| Pregunta | Secuencial (s) | Paralelo (s) | Aceleración | Mismos aspectos | Jaccard URLs | Hallazgos S/P | Coste S/P (USD) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in self.results:
            s, p, c = r.modes.get("sequential"), r.modes.get("parallel"), r.comparison
            if not (s and p and c):
                continue
            lines.append(
                f"| {r.id} | {s.wall_s:.1f} | {p.wall_s:.1f} | {c.speedup:.2f}x | {'sí' if c.same_aspects else 'no'} | "
                f"{c.url_jaccard:.2f} | {s.findings}/{p.findings} | {s.cost_usd:.4f}/{p.cost_usd:.4f} |"
            )
        summary = self.summary()
        if "median_speedup" in summary:
            lines.append("")
            lines.append(
                f"Mediana de aceleración: {summary['median_speedup']}x · mismos aspectos en "
                f"{summary['same_aspects_rate']:.0%} de las preguntas · mediana Jaccard de URLs "
                f"{summary['median_url_jaccard']}"
            )
        return "\n".join(lines)


def compare(seq: ModeMetrics, par: ModeMetrics) -> Comparison:
    return Comparison(
        speedup=round(seq.wall_s / par.wall_s, 3) if par.wall_s > 0 else float("inf"),
        same_aspects=seq.aspects_covered == par.aspects_covered,
        url_jaccard=round(jaccard(set(seq.urls), set(par.urls)), 3),
        findings_delta=par.findings - seq.findings,
    )


async def get_plan(coordinator: Coordinator, question: Question, plans_dir: Path | None) -> ResearchPlan:
    """Plan cacheado en disco si existe; si no, se genera una vez y se guarda."""
    path = plans_dir / f"{question.id}.json" if plans_dir else None
    if path is not None and path.exists():
        return ResearchPlan.model_validate_json(path.read_text(encoding="utf-8"))
    plan, _usage = await coordinator.propose_plan(question.text)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return plan


async def run_benchmark(
    coordinator: Coordinator,
    questions: Sequence[Question],
    executors: Sequence[Executor],
    plans_dir: Path | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> BenchmarkReport:
    report = BenchmarkReport()
    notify = on_progress or (lambda _msg: None)
    for i, question in enumerate(questions):
        plan = await get_plan(coordinator, question, plans_dir)
        ordered = list(executors) if i % 2 == 0 else list(reversed(executors))
        modes: dict[str, ModeMetrics] = {}
        for executor in ordered:
            notify(f"{question.id}: {executor.mode} ({len(plan.tasks)} tareas)")
            run = await coordinator.run_plan(plan, executor)
            modes[executor.mode] = ModeMetrics.from_run(plan, run)
        comparison = None
        if "sequential" in modes and "parallel" in modes:
            comparison = compare(modes["sequential"], modes["parallel"])
        report.results.append(
            QuestionResult(
                id=question.id,
                question=question.text,
                plan=plan.model_dump(),
                mode_order=[e.mode for e in ordered],
                modes=modes,
                comparison=comparison,
            )
        )
    return report
