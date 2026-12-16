"""HookBus: orden, encadenado de modify, corte en el primer deny y traza."""

from __future__ import annotations

import pytest

from mars.guardrails import GuardrailDenied, Hook, HookBus, HookPoint, allow, deny, modify
from mars.observability import Tracer

P = HookPoint.PRE_SESSION


def test_without_hooks_value_passes_unchanged():
    outcome = HookBus().run(P, "valor", agent="app")
    assert outcome.allowed and outcome.value == "valor"


def test_modify_chains_in_registration_order():
    bus = HookBus(
        [
            Hook("upper", P, lambda e: modify(e.value.upper(), "mayúsculas")),
            Hook("suffix", P, lambda e: modify(e.value + "!", "sufijo")),
        ]
    )
    assert bus.run(P, "hola", agent="app").value == "HOLA!"


def test_first_deny_stops_the_chain():
    calls = []

    def later(event):
        calls.append(event)
        return allow()

    bus = HookBus([Hook("no", P, lambda e: deny("motivo")), Hook("later", P, later)])
    outcome = bus.run(P, "x", agent="app")
    assert not outcome.allowed
    assert outcome.rule == "no" and outcome.denied.reason == "motivo"
    assert calls == []


def test_hooks_only_run_for_their_point():
    bus = HookBus([Hook("other", HookPoint.PRE_REPORT, lambda e: deny("no toca"))])
    assert bus.run(P, "x", agent="app").allowed


def test_every_execution_is_traced():
    tracer = Tracer()
    span = tracer.span("app")
    bus = HookBus([Hook("ok", P, lambda e: allow()), Hook("no", P, lambda e: deny("motivo"))])
    bus.run(P, "x", agent="app", span=span, subject="pregunta")
    events = [e.payload for e in tracer.of_type("hook")]
    assert [(e["rule"], e["decision"]) for e in events] == [("ok", "allow"), ("no", "deny")]
    assert events[1]["point"] == "pre_session" and events[1]["reason"] == "motivo"
    assert events[0]["subject"] == "pregunta"


def test_trace_subject_is_truncated():
    tracer = Tracer()
    HookBus([Hook("ok", P, lambda e: allow())]).run(P, "x", agent="app", span=tracer.span("app"), subject="a" * 1000)
    assert len(tracer.of_type("hook")[0].payload["subject"]) < 210


def test_check_raises_on_deny():
    bus = HookBus([Hook("no", P, lambda e: deny("motivo"))])
    with pytest.raises(GuardrailDenied) as exc:
        bus.check(P, "x", agent="app")
    assert exc.value.rule == "no" and "motivo" in str(exc.value)


def test_duplicate_hook_rejected():
    bus = HookBus([Hook("a", P, lambda e: allow())])
    with pytest.raises(ValueError):
        bus.register(Hook("a", P, lambda e: allow()))


def test_hooks_receive_agent_and_meta():
    seen = {}

    def spy(event):
        seen.update(agent=event.agent, meta=event.meta)
        return allow()

    HookBus([Hook("spy", P, spy)]).run(P, "x", agent="subagent:T1", tool="fetch_url")
    assert seen == {"agent": "subagent:T1", "meta": {"tool": "fetch_url"}}
