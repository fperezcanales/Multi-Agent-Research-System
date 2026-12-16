import pytest

from mars.agents import Aspect, PlanError, ResearchPlan, TaskSpec, validate_plan
from mars.agents.contracts import SubmitFindingsInput
from mars.core.tools import Tool, ToolInput


def plan(tasks, aspects=("A1", "A2")):
    return ResearchPlan(
        aspects=[Aspect(id=a, description=f"aspecto {a}") for a in aspects],
        tasks=[TaskSpec(id=t, objective=f"investigar {t}", aspects=list(a)) for t, a in tasks],
    )


def test_valid_plan_passes():
    validate_plan(plan([("T1", ["A1"]), ("T2", ["A2"])]), min_tasks=2, max_tasks=6)


@pytest.mark.parametrize(
    ("p", "fragment"),
    [
        (plan([("T1", ["A1", "A2"])]), "entre 2 y 6 tareas"),
        (plan([(f"T{i}", ["A1", "A2"]) for i in range(7)]), "entre 2 y 6 tareas"),
        (plan([("T1", ["A1"]), ("T1", ["A2"])]), "ids de tarea repetidos"),
        (plan([("T1", ["A1"]), ("T2", ["A9"])]), "aspectos inexistentes"),
        (plan([("T1", ["A1"]), ("T2", ["A1"])]), "aspectos sin ninguna tarea: ['A2']"),
        (plan([("T1", ["A1"]), ("T2", [])]), "no cubre ningún aspecto"),
        (plan([("T1", ["A1"]), ("T2", ["A2"])], aspects=("A1", "A1", "A2")), "ids de aspecto repetidos"),
    ],
)
def test_invalid_plans_explain_why(p, fragment):
    with pytest.raises(PlanError) as exc:
        validate_plan(p, min_tasks=2, max_tasks=6)
    assert fragment in str(exc.value)


def _all_objects(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for v in schema.values():
            yield from _all_objects(v)
    elif isinstance(schema, list):
        for v in schema:
            yield from _all_objects(v)


async def _noop(_):
    return ""


@pytest.mark.parametrize("model", [ResearchPlan, SubmitFindingsInput])
def test_nested_schemas_are_inlined_and_closed(model):
    schema = Tool("t", "d", model, _noop).definition()["input_schema"]
    text = str(schema)
    assert "$ref" not in text and "$defs" not in text
    objects = list(_all_objects(schema))
    assert len(objects) >= 2
    assert all(o["additionalProperties"] is False for o in objects)


def test_field_named_title_survives_schema_cleanup():
    class WithTitle(ToolInput):
        title: str

    schema = Tool("t", "d", WithTitle, _noop).definition()["input_schema"]
    assert "title" in schema["properties"] and schema["required"] == ["title"]
