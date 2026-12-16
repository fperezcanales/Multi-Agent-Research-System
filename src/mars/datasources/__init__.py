"""Extensión: fuentes de datos por API con credenciales gestionadas por la aplicación y cálculos deterministas."""

from .compute import ComputeError, ComputeInput, Filter, records_of, run_computation
from .connector import (
    ApiConnector,
    ApiResponse,
    DataSourceError,
    DataSourceSettings,
    EndpointSpec,
    ParamSpec,
    check_params,
    input_model,
)
from .toolkit import DataToolkit, summarize

__all__ = [
    "ApiConnector",
    "ApiResponse",
    "ComputeError",
    "ComputeInput",
    "DataSourceError",
    "DataSourceSettings",
    "DataToolkit",
    "EndpointSpec",
    "Filter",
    "ParamSpec",
    "check_params",
    "input_model",
    "records_of",
    "run_computation",
    "summarize",
]
