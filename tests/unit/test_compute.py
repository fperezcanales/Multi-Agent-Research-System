"""Cálculos deterministas: la cifra la produce la aplicación, de forma exacta y reproducible."""

from __future__ import annotations

import pytest

from mars.datasources import ComputeError, ComputeInput, records_of, run_computation
from mars.datasources.compute import claim_of, describe

GASTOS = [
    {"id": 1, "fecha": "2026-01-15", "monto": "0.10", "categoria": {"nombre": "Insumos"}},
    {"id": 2, "fecha": "2026-01-20", "monto": 0.2, "categoria": {"nombre": "Insumos"}},
    {"id": 3, "fecha": "2026-02-03", "monto": 1500, "categoria": {"nombre": "Arriendo"}},
    {"id": 4, "fecha": "2025-12-30", "monto": 99, "categoria": {"nombre": "Insumos"}},
]


def spec(**kw):
    base = {"evidence_id": "E1", "label": "Total", "operation": "sum", "field": "monto", "filters": [], "group_by": "", "group_chars": 0}
    return ComputeInput.model_validate(base | kw)


def test_sum_is_exact_decimal():
    out = run_computation(GASTOS, spec(filters=[{"field": "fecha", "op": "startswith", "value": "2026"}]))
    assert out == {"matched": 3, "result": "1500.30"}  # 0.10 + 0.2 sin error de coma flotante


@pytest.mark.parametrize(
    ("operation", "expected"), [("count", "4"), ("avg", "399.83"), ("min", "0.10"), ("max", "1500.00")]
)
def test_operations(operation, expected):
    assert run_computation(GASTOS, spec(operation=operation, field="" if operation == "count" else "monto"))["result"] == expected


def test_group_by_month_with_prefix():
    out = run_computation(GASTOS, spec(group_by="fecha", group_chars=7))
    assert out["groups"] == {"2025-12": "99.00", "2026-01": "0.30", "2026-02": "1500.00"}


def test_group_by_nested_field():
    out = run_computation(GASTOS, spec(operation="count", field="", group_by="categoria.nombre"))
    assert out["groups"] == {"Arriendo": "1", "Insumos": "3"}


@pytest.mark.parametrize(
    ("op", "value", "ids"),
    [("gt", "100", [3]), ("lte", "0.2", [1, 2]), ("eq", "1500", [3]), ("ne", "99", [1, 2, 3]), ("lt", "2026-01-16", [1, 4])],
)
def test_filters_compare_numbers_and_iso_dates(op, value, ids):
    field = "fecha" if "-" in value else "monto"
    out = run_computation(GASTOS, spec(operation="count", field="", filters=[{"field": field, "op": op, "value": value}]))
    assert out["result"] == str(len(ids))


def test_contains_is_case_insensitive():
    out = run_computation(GASTOS, spec(operation="count", field="", filters=[{"field": "categoria.nombre", "op": "contains", "value": "insu"}]))
    assert out["result"] == "3"


def test_non_numeric_values_are_an_error_not_skipped():
    with pytest.raises(ComputeError, match="1 de 4"):
        run_computation([*GASTOS[:3], {"monto": "n/d"}], spec())


def test_sum_needs_a_field():
    with pytest.raises(ComputeError):
        run_computation(GASTOS, spec(field=""))


def test_too_many_groups():
    with pytest.raises(ComputeError, match="grupos"):
        run_computation([{"k": i, "monto": 1} for i in range(60)], spec(group_by="k"))


def test_empty_selection():
    out = run_computation(GASTOS, spec(filters=[{"field": "fecha", "op": "startswith", "value": "1999"}]))
    assert out == {"matched": 0, "result": "sin datos"}


def test_records_of_shapes():
    assert records_of(GASTOS) == GASTOS
    assert records_of({"data": GASTOS, "total": 4}) == GASTOS
    assert records_of({"result": {"items": GASTOS}}, "result.items") == GASTOS
    with pytest.raises(ComputeError):
        records_of({"a": [], "b": []})
    with pytest.raises(ComputeError):
        records_of({"data": GASTOS}, "items")
    with pytest.raises(ComputeError):
        records_of([1, 2])


def test_claim_and_description_are_written_by_the_app():
    s = spec(label="Gasto de 2026", filters=[{"field": "fecha", "op": "startswith", "value": "2026"}])
    out = run_computation(GASTOS, s)
    assert claim_of(s, out) == "Gasto de 2026: 1500.30 (3 registros)"
    assert describe(s, "E1") == 'sum(monto) sobre E1 donde fecha startswith "2026"'
