"""MiniHeuristic: Principled Evaluation, Optimization & Small-Model Empowerment for Heuristic Learning."""

from miniheuristic.eval import (
    HEvalReport,
    IntegrityReport,
    check_source_integrity,
    evaluate_solution,
    evaluate_suite,
    verify_submission,
)
from miniheuristic.opt import autotune_params, format_failure_slice
from miniheuristic.tasks import TASK_REGISTRY, BaseTask, TaskEvalResult, register_task

__version__ = "0.2.0"

__all__ = [
    "BaseTask",
    "HEvalReport",
    "IntegrityReport",
    "TASK_REGISTRY",
    "TaskEvalResult",
    "autotune_params",
    "check_source_integrity",
    "evaluate_solution",
    "evaluate_suite",
    "format_failure_slice",
    "register_task",
    "verify_submission",
]
