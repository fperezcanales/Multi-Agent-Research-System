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
    """Fase 2: coordinador que delega en subagentes aislados."""
    import anthropic

    from .agents import Coordinator
    from .core.config import load_settings
    from .observability import Tracer

    settings = load_settings(config)
    tracer = Tracer()
    tracer.sink = trace_dir / f"{tracer.trace_id}.jsonl"
    coordinator = Coordinator.from_settings(settings, anthropic.AsyncAnthropic(), tracer)
    report = asyncio.run(coordinator.run(question))

    typer.echo(report.text or "(sin informe)")
    typer.echo("\nHallazgos citables:")
    for f in report.findings:
        typer.echo(f"  [{f.id}] ({f.task_id}) {f.claim} — {f.url}")
    total = report.total_usage
    typer.echo(
        f"\n[{report.stop.value}] tareas={len(report.subagent_results)} hallazgos={len(report.findings)} "
        f"descartados={sum(len(r.discarded) for r in report.subagent_results)} "
        f"evidencias={len(report.evidence)} coste≈${total.cost_usd:.4f}"
    )
    typer.echo(f"traza: {tracer.sink}")


if __name__ == "__main__":
    app()
