"""Fase 5: HookBus, políticas deterministas y CitationVerifier.

Las políticas por defecto están en mars.guardrails.policies (default_hooks);
no se importan aquí para que el runner pueda usar el HookBus sin depender de
los agentes.
"""

from .citations import CitationCheck, CitationVerifier
from .hooks import (
    Decision,
    GuardrailDenied,
    Hook,
    HookBus,
    HookEvent,
    HookOutcome,
    HookPoint,
    allow,
    deny,
    modify,
)

__all__ = [
    "CitationCheck",
    "CitationVerifier",
    "Decision",
    "GuardrailDenied",
    "Hook",
    "HookBus",
    "HookEvent",
    "HookOutcome",
    "HookPoint",
    "allow",
    "deny",
    "modify",
]
