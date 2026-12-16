from types import SimpleNamespace

import pytest

from mars.core import Budget, BudgetLimits, StopReason, estimate_cost


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def usage(i=1_000_000, o=0, r=0, w=0):
    return SimpleNamespace(
        input_tokens=i, output_tokens=o, cache_read_input_tokens=r, cache_creation_input_tokens=w
    )


def test_iteration_limit():
    budget = Budget(BudgetLimits(max_iterations=2))
    budget.start()
    assert budget.check_before_model_call() is None
    budget.record_model_call("claude-opus-5-5", usage(0))
    budget.record_model_call("claude-opus-5-5", usage(0))
    assert budget.check_before_model_call() is StopReason.MAX_ITERATIONS


def test_wall_clock_limit_uses_injected_clock():
    clock = FakeClock()
    budget = Budget(BudgetLimits(max_wall_seconds=10), clock=clock)
    budget.start()
    clock.now += 9.5
    assert budget.check_before_model_call() is None
    assert budget.remaining_seconds() == pytest.approx(0.5)
    clock.now += 1
    assert budget.check_before_model_call() is StopReason.TIMEOUT


def test_cost_limit():
    budget = Budget(BudgetLimits(max_cost_usd=5.0))
    budget.start()
    budget.record_model_call("claude-opus-5-5", usage(i=1_000_000))  # 4 USD
    assert budget.check_before_model_call() is None
    budget.record_model_call("claude-opus-5-5", usage(i=250_000))  # +1 USD
    assert budget.check_before_model_call() is StopReason.BUDGET


def test_tool_call_limit():
    budget = Budget(BudgetLimits(max_tool_calls=2))
    assert budget.try_consume_tool_call()
    assert budget.try_consume_tool_call()
    assert not budget.try_consume_tool_call()
    assert budget.tool_calls == 2


def test_estimate_cost_includes_cache():
    cost = estimate_cost("claude-opus-5-5", usage(i=1_000_000, o=1_000_000, r=1_000_000, w=1_000_000))
    assert cost == pytest.approx(4 + 20 + 0.2 + 5)


def test_unknown_model_costs_zero():
    assert estimate_cost("modelo-desconocido", usage()) == 0.0


def test_usage_accumulates():
    budget = Budget(BudgetLimits())
    budget.record_model_call("claude-opus-5-5", usage(i=10, o=5, r=3))
    budget.record_model_call("claude-opus-5-5", usage(i=20, o=5, r=7))
    assert (budget.usage.input_tokens, budget.usage.output_tokens) == (30, 10)
    assert budget.usage.cache_read_input_tokens == 10
    assert budget.iterations == 2
