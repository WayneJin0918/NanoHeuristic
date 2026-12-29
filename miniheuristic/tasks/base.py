"""Base abstractions for MiniHeuristic downstream tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskEvalResult:
    """Structured result of evaluating a heuristic solution on a single split."""

    task_name: str
    split: str  # "id" or "ood"
    score: float  # normalized 0.0 .. 100.0
    per_seed_scores: list[float]
    latency_ms: float  # ms per step (or per sample for vision)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "split": self.split,
            "score": round(float(self.score), 3),
            "per_seed_scores": [round(float(x), 3) for x in self.per_seed_scores],
            "latency_ms": round(float(self.latency_ms), 4),
            "diagnostics": self.diagnostics,
            "error": self.error,
        }


class BaseTask:
    """Abstract base class for a MiniHeuristic benchmark task."""

    name: str = ""
    domain: str = ""
    interface_hint: str = ""
    target_latency_ms: float = 1.0  # reference latency for full speed score

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        raise NotImplementedError
