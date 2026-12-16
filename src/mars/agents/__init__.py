"""Fase 2: Coordinator, Subagent y prompts."""

from .contracts import (
    Aspect,
    DiscardedFinding,
    Evidence,
    Finding,
    PlanError,
    ResearchPlan,
    SubagentResult,
    TaskSpec,
    validate_plan,
)
from .coordinator import Coordinator, CoordinatorSettings, ResearchReport
from .evidence import EvidenceStore
from .subagent import Subagent, SubagentSettings

__all__ = [
    "Aspect",
    "Coordinator",
    "CoordinatorSettings",
    "DiscardedFinding",
    "Evidence",
    "EvidenceStore",
    "Finding",
    "PlanError",
    "ResearchPlan",
    "ResearchReport",
    "Subagent",
    "SubagentResult",
    "SubagentSettings",
    "TaskSpec",
    "validate_plan",
]
