"""Fase 3: SequentialExecutor y ParallelExecutor."""

from .executor import Executor, ParallelExecutor, SequentialExecutor, make_executor, run_isolated

__all__ = ["Executor", "ParallelExecutor", "SequentialExecutor", "make_executor", "run_isolated"]
