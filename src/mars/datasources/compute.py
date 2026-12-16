"""Cálculos deterministas sobre los registros de una evidencia de datos.

El subagente decide qué calcular (operación, campo, filtros, agrupación); la
aplicación lo ejecuta. Así una cifra del informe nunca la produce el LLM: viene
de aquí y se puede recalcular a partir de la evidencia guardada.

Aritmética con Decimal sobre la representación textual de cada valor, para que
sumar importes no arrastre errores de coma flotante.
"""

from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import Field

from ..core.tools import ToolInput

Operation = Literal["count", "sum", "avg", "min", "max"]
FilterOp = Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains", "startswith"]
MAX_GROUPS = 50


class ComputeError(ValueError):
    """La operación no se puede hacer sobre estos datos. El mensaje se devuelve al subagente."""


class Filter(ToolInput):
    field: str = Field(description="Campo del registro; admite rutas con punto, p. ej. categoria.nombre.")
    op: FilterOp
    value: str = Field(description="Valor a comparar. Números y fechas ISO se comparan como tales.")


class ComputeInput(ToolInput):
    evidence_id: str = Field(description="Evidencia de datos (E#) sobre la que se calcula.")
    label: str = Field(description="Qué representa la cifra, p. ej. 'Gasto total de 2026'.")
    operation: Operation
    field: str = Field(description="Campo a agregar. Para count puede ir vacío.")
    filters: list[Filter] = Field(description="Filtros que deben cumplir todos los registros. Lista vacía si no hay.")
    group_by: str = Field(description="Campo por el que agrupar. Vacío para un único resultado.")
    group_chars: int = Field(
        description="Si es mayor que 0, agrupa por los primeros N caracteres del valor (7 en una fecha ISO = mes)."
    )


def records_of(data: Any, records_path: str = "") -> list[dict[str, Any]]:
    """Lista de registros de una respuesta JSON.

    records_path apunta a la lista ("data", "result.items"). Sin ruta: la
    respuesta misma si es una lista, o la única clave cuyo valor es una lista.
    """
    node = data
    if records_path:
        for part in records_path.split("."):
            if not isinstance(node, dict) or part not in node:
                raise ComputeError(f"la respuesta no tiene la ruta '{records_path}'")
            node = node[part]
    elif isinstance(node, dict):
        lists = [v for v in node.values() if isinstance(v, list)]
        if len(lists) != 1:
            raise ComputeError("la respuesta no tiene una única lista de registros; configura records_path")
        node = lists[0]
    if not isinstance(node, list):
        raise ComputeError("los registros no son una lista")
    if not all(isinstance(r, dict) for r in node):
        raise ComputeError("algún registro no es un objeto JSON")
    return node


def get_path(record: dict[str, Any], path: str) -> Any:
    node: Any = record
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def to_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None


def _compare(left: Any, op: str, right: str) -> bool:
    if left is None:
        return op == "ne"
    if op == "contains":
        return right.casefold() in str(left).casefold()
    if op == "startswith":
        return str(left).startswith(right)
    ln, rn = to_decimal(left), to_decimal(right)
    a, b = (ln, rn) if ln is not None and rn is not None else (str(left), right)
    match op:
        case "eq":
            return a == b
        case "ne":
            return a != b
        case "gt":
            return a > b
        case "gte":
            return a >= b
        case "lt":
            return a < b
        case "lte":
            return a <= b
    raise ComputeError(f"operador desconocido: {op}")


def _aggregate(values: list[Any], operation: str, field: str) -> Decimal | int | None:
    if operation == "count":
        return len(values)
    numbers = [to_decimal(v) for v in values]
    bad = sum(1 for n in numbers if n is None)
    if bad:
        raise ComputeError(f"{bad} de {len(values)} registros no tienen un número en '{field}'")
    if not numbers:
        return None
    match operation:
        case "sum":
            return sum(numbers, Decimal(0))
        case "avg":
            return sum(numbers, Decimal(0)) / len(numbers)
        case "min":
            return min(numbers)
        case "max":
            return max(numbers)
    raise ComputeError(f"operación desconocida: {operation}")


def fmt(value: Decimal | int | None) -> str:
    if value is None:
        return "sin datos"
    if isinstance(value, int):
        return str(value)
    # Redondeo comercial (0,005 sube), no el bancario por defecto de Decimal.
    return f"{value.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):f}"


def run_computation(records: list[dict[str, Any]], spec: ComputeInput) -> dict[str, Any]:
    """Ejecuta la operación. Devuelve {matched, result} o {matched, groups}, ya formateados."""
    if spec.operation != "count" and not spec.field:
        raise ComputeError(f"la operación {spec.operation} necesita un campo")
    if spec.group_chars < 0:
        raise ComputeError("group_chars no puede ser negativo")
    matched = [r for r in records if all(_compare(get_path(r, f.field), f.op, f.value) for f in spec.filters)]
    values_of = (lambda rs: rs) if spec.operation == "count" else (lambda rs: [get_path(r, spec.field) for r in rs])
    if not spec.group_by:
        return {"matched": len(matched), "result": fmt(_aggregate(values_of(matched), spec.operation, spec.field))}

    groups: dict[str, list[dict[str, Any]]] = {}
    for r in matched:
        key = get_path(r, spec.group_by)
        key = "(vacío)" if key is None else str(key)
        if spec.group_chars:
            key = key[: spec.group_chars]
        groups.setdefault(key, []).append(r)
    if len(groups) > MAX_GROUPS:
        raise ComputeError(f"{len(groups)} grupos (máximo {MAX_GROUPS}); filtra más o agrupa por otro campo")
    return {
        "matched": len(matched),
        "groups": {k: fmt(_aggregate(values_of(rs), spec.operation, spec.field)) for k, rs in sorted(groups.items())},
    }


def describe(spec: ComputeInput, evidence_id: str) -> str:
    """Descripción canónica de la operación; es la «cita» de un hallazgo calculado."""
    target = "registros" if spec.operation == "count" else spec.field
    parts = [f"{spec.operation}({target}) sobre {evidence_id}"]
    if spec.filters:
        parts.append("donde " + " y ".join(f"{f.field} {f.op} {json.dumps(f.value, ensure_ascii=False)}" for f in spec.filters))
    if spec.group_by:
        parts.append(f"agrupado por {spec.group_by}" + (f"[:{spec.group_chars}]" if spec.group_chars else ""))
    return " ".join(parts)


def claim_of(spec: ComputeInput, outcome: dict[str, Any]) -> str:
    """La afirmación la escribe la aplicación: la etiqueta del subagente más el número calculado aquí."""
    label = spec.label.strip() or "Resultado"
    if "groups" in outcome:
        body = "; ".join(f"{k}: {v}" for k, v in outcome["groups"].items()) or "sin datos"
        return f"{label} — {body} ({outcome['matched']} registros)"
    return f"{label}: {outcome['result']} ({outcome['matched']} registros)"
