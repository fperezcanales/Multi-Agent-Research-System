"""Punto de entrada de la CLI."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer

app = typer.Typer(help="Multi-Agent Research System")

SINGLE_AGENT_SYSTEM = """Eres un agente de investigación. Respondes en el idioma de la pregunta.
Usa fetch_url para leer las fuentes que necesites y cita la URL de cada dato que uses.
Si una herramienta devuelve un error, decide si reintentar con otros argumentos o seguir sin ella.
Cuando tengas suficiente información, responde de forma concisa y termina."""


@app.callback()
def main() -> None:
    """Multi-Agent Research System."""


@app.command()
def ask(
    question: str = typer.Argument(..., help="Pregunta a investigar."),
    effort: str = typer.Option(None, help="Esfuerzo del modelo (low, medium, high, xhigh, max)."),
    max_iterations: int = typer.Option(None, help="Máximo de iteraciones del ciclo."),
    trace_dir: Path = typer.Option(Path("data/traces"), help="Carpeta donde se guarda la traza JSONL."),
    config: Path = typer.Option(None, help="Ruta a un TOML de configuración."),
) -> None:
    """Fase 1: un solo agente con fetch_url y control del ciclo."""
    import anthropic

    from .core import AgentConfig, AgentRunner, Budget, BudgetLimits, ToolRegistry
    from .core.config import load_settings
    from .observability import Tracer
    from .tools import make_fetch_tool

    settings = load_settings(config)
    limits = settings.budget.coordinator.limits()
    if max_iterations is not None:
        limits = BudgetLimits(**{**limits.__dict__, "max_iterations": max_iterations})

    tracer = Tracer()
    tracer.sink = trace_dir / f"{tracer.trace_id}.jsonl"
    runner = AgentRunner(
        client=anthropic.AsyncAnthropic(),
        config=AgentConfig(
            name="agent",
            model=settings.models.coordinator,
            system=SINGLE_AGENT_SYSTEM,
            effort=effort or settings.models.coordinator_effort,
        ),
        registry=ToolRegistry([make_fetch_tool()]),
        budget=Budget(limits),
        span=tracer.span("agent"),
    )
    result = asyncio.run(runner.run(question))

    typer.echo(result.final_text or "(sin respuesta)")
    typer.echo("")
    typer.echo(
        f"[{result.stop.value}] iteraciones={result.iterations} herramientas={result.tool_calls} "
        f"tokens_in={result.usage.input_tokens} tokens_out={result.usage.output_tokens} "
        f"cache_read={result.usage.cache_read_input_tokens} coste≈${result.usage.cost_usd:.4f}"
    )
    if result.detail:
        typer.echo(f"detalle: {result.detail}")
    typer.echo(f"traza: {tracer.sink}")


@app.command()
def research(
    question: str = typer.Argument(..., help="Pregunta compleja a investigar."),
    trace_dir: Path = typer.Option(Path("data/traces"), help="Carpeta donde se guarda la traza JSONL."),
    config: Path = typer.Option(None, help="Ruta a un TOML de configuración."),
) -> None:
    """Coordinador con subagentes aislados, rondas de cobertura y guardrails (fases 2, 4 y 5)."""
    import anthropic

    from .agents import Coordinator
    from .core.config import load_settings
    from .observability import Tracer

    settings = load_settings(config)
    tracer = Tracer()
    tracer.sink = trace_dir / f"{tracer.trace_id}.jsonl"
    coordinator = Coordinator.from_settings(settings, anthropic.AsyncAnthropic(), tracer)
    report = asyncio.run(coordinator.run(question))
    if report.blocked:
        typer.echo(f"[blocked] sesión bloqueada por la política {report.blocked}")
        typer.echo(f"traza: {tracer.sink}")
        raise typer.Exit(code=2)

    typer.echo(report.full_text() or "(sin informe)")
    typer.echo("\nHallazgos citables:")
    for f in report.findings:
        typer.echo(f"  [{f.id}] ({f.task_id}) {f.claim} — {f.url}")
    if report.coverage:
        typer.echo("\nCobertura por ronda:")
        for c in report.coverage:
            status = " ".join(f"{a.aspect_id}={a.status}" for a in c.aspects)
            typer.echo(f"  ronda {c.round}: {c.score:.0%} ({c.source}) {status}")
    total = report.total_usage
    typer.echo(
        f"\n[{report.stop.value}] rondas={report.rounds} tareas={len(report.subagent_results)} "
        f"hallazgos={len(report.findings)} "
        f"descartados={sum(len(r.discarded) for r in report.subagent_results)} "
        f"evidencias={len(report.evidence)} coste≈${total.cost_usd:.4f}"
    )
    if report.citation_check is not None:
        c = report.citation_check
        typer.echo(
            f"citas: {c.supported}/{c.sentences} frases respaldadas, correcciones={report.report_corrections}, "
            f"sin respaldo antes de limpiar={len(c.unsupported)}, ids inválidos={c.invalid_ids or '-'}"
        )
    typer.echo(f"traza: {tracer.sink}")


@app.command()
def sources(config: Path = typer.Option(None, help="Ruta a un TOML de configuración.")) -> None:
    """Lista las fuentes de datos configuradas y comprueba sus variables de entorno. No llama a ninguna API."""
    from .core.config import load_settings
    from .datasources import ApiConnector

    settings = load_settings(config)
    if not settings.datasources:
        typer.echo("No hay fuentes de datos configuradas ([[datasources]] en el TOML).")
        return
    for ds in settings.datasources:
        missing = ApiConnector(ds).missing_env()
        state = "lista" if not missing else "faltan variables: " + ", ".join(missing)
        typer.echo(f"{ds.name} ({ds.base_url}): {state}")
        for e in ds.endpoints:
            params = ", ".join(f"{p.name}:{p.type}" for p in e.params) or "-"
            typer.echo(f"  {e.tool}  GET {e.path}  ({params})  {e.description}")


@app.command()
def bench(
    questions: Path = typer.Option(Path("bench/questions.toml"), help="Archivo TOML de preguntas."),
    plans_dir: Path = typer.Option(Path("bench/plans"), help="Carpeta de planes reutilizables."),
    out_dir: Path = typer.Option(Path("data/bench"), help="Carpeta de resultados."),
    limit: int = typer.Option(None, help="Ejecutar solo las N primeras preguntas."),
    max_concurrency: int = typer.Option(None, help="Concurrencia del modo paralelo."),
    config: Path = typer.Option(None, help="Ruta a un TOML de configuración."),
) -> None:
    """Fase 3: benchmark secuencial vs. paralelo sobre los mismos planes. Tiene coste real."""
    import anthropic

    from .agents import Coordinator
    from .core.config import load_settings
    from .execution import ParallelExecutor, SequentialExecutor
    from .execution.benchmark import load_questions, run_benchmark
    from .observability import Tracer

    settings = load_settings(config)
    items = load_questions(questions)[:limit] if limit else load_questions(questions)
    tracer = Tracer()
    tracer.sink = out_dir / f"{tracer.trace_id}.trace.jsonl"
    coordinator = Coordinator.from_settings(settings, anthropic.AsyncAnthropic(), tracer)
    timeout = settings.execution.task_timeout_seconds
    executors = [
        SequentialExecutor(timeout),
        ParallelExecutor(max_concurrency or settings.execution.max_concurrency, timeout),
    ]
    report = asyncio.run(run_benchmark(coordinator, items, executors, plans_dir, on_progress=typer.echo))

    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"{tracer.trace_id}.json"
    result_path.write_text(report.to_json(), encoding="utf-8")
    typer.echo("")
    typer.echo(report.to_markdown())
    typer.echo(f"\nresultados: {result_path}\ntraza: {tracer.sink}")


if __name__ == "__main__":
    app()
