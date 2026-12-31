"""NanoHeuristic: Ultra-Minimalist Benchmark, Evaluation & Optimization Harness for Heuristic Learning.

Inspired by Jiayi Weng (@trinkle23897), "Beating Neural Nets with Code":
  - Blog: https://trinkle23897.github.io/beating-neural-nets/
  - GitHub: https://github.com/Trinkle23897/beating-neural-nets
"""

from nanoheuristic.eval import (
    HEvalReport,
    IntegrityReport,
    check_source_integrity,
    evaluate_solution,
    evaluate_suite,
    verify_submission,
)
from nanoheuristic.hli import (
    HLIBreakdown,
    LearningLedger,
    compute_hli,
    run_audited_learning_session,
)
from nanoheuristic.opt import autotune_params, format_failure_slice
from nanoheuristic.tasks import (
    TASK_REGISTRY,
    BaseTask,
    TaskEvalResult,
    register_simple_task,
    register_task,
    tasks_for_track,
)

__version__ = "0.6.0"

__all__ = [
    "BaseTask",
    "HEvalReport",
    "HLIBreakdown",
    "IntegrityReport",
    "LearningLedger",
    "TASK_REGISTRY",
    "TaskEvalResult",
    "autotune_params",
    "check_source_integrity",
    "compute_hli",
    "evaluate_solution",
    "evaluate_suite",
    "format_failure_slice",
    "register_simple_task",
    "register_task",
    "run_audited_learning_session",
    "tasks_for_track",
    "verify_submission",
]
