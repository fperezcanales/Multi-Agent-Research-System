"""Carga de config/default.toml en objetos tipados."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel

from ..datasources.connector import DataSourceSettings
from .budget import BudgetLimits

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "config" / "default.toml"


class ModelsSettings(BaseModel):
    coordinator: str = "claude-opus-5-5"
    coordinator_effort: str = "high"
    subagent: str = "claude-opus-5-5"
    subagent_effort: str = "low"
    evaluator_effort: str = "medium"


class BudgetSettings(BaseModel):
    max_iterations: int = 20
    max_tool_calls: int | None = None
    max_wall_seconds: float | None = None
    max_cost_usd: float | None = None

    def limits(self) -> BudgetLimits:
        return BudgetLimits(**self.model_dump())


class BudgetsSettings(BaseModel):
    coordinator: BudgetSettings = BudgetSettings(max_iterations=20, max_wall_seconds=900)
    subagent: BudgetSettings = BudgetSettings(max_iterations=12, max_tool_calls=25, max_wall_seconds=240)


class PlanningSettings(BaseModel):
    min_tasks: int = 2
    max_tasks: int = 6
    max_sources_per_task: int = 5


class ExecutionSettings(BaseModel):
    mode: str = "parallel"
    max_concurrency: int = 4
    task_timeout_seconds: float | None = 300


class CoverageSettings(BaseModel):
    threshold: float = 0.8
    max_refinement_rounds: int = 2


class GuardrailsSettings(BaseModel):
    question_min_chars: int = 10
    question_max_chars: int = 2000
    blocked_domains: list[str] = []
    allow_private_hosts: bool = False
    web_result_max_chars: int = 20_000
    max_tasks_per_session: int = 12
    report_min_claim_chars: int = 30
    report_max_corrections: int = 1


class Settings(BaseModel):
    models: ModelsSettings = ModelsSettings()
    budget: BudgetsSettings = BudgetsSettings()
    planning: PlanningSettings = PlanningSettings()
    execution: ExecutionSettings = ExecutionSettings()
    coverage: CoverageSettings = CoverageSettings()
    guardrails: GuardrailsSettings = GuardrailsSettings()
    datasources: list[DataSourceSettings] = []


def load_settings(path: Path | None = None) -> Settings:
    path = path or DEFAULT_CONFIG
    if not path.exists():
        return Settings()
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    known = {k: v for k, v in data.items() if k in Settings.model_fields}
    return Settings.model_validate(known)
