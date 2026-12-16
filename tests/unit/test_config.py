from mars.core.config import DEFAULT_CONFIG, load_settings


def test_default_config_file_loads():
    assert DEFAULT_CONFIG.exists()
    s = load_settings()
    assert s.models.coordinator == "claude-opus-5-5"
    assert s.models.subagent_effort == "low"
    assert s.budget.coordinator.limits().max_iterations == 20
    sub = s.budget.subagent.limits()
    assert (sub.max_iterations, sub.max_tool_calls, sub.max_wall_seconds) == (12, 25, 240)


def test_missing_file_falls_back_to_defaults(tmp_path):
    s = load_settings(tmp_path / "no-existe.toml")
    assert s.budget.subagent.max_tool_calls == 25
