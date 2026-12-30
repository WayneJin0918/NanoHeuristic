"""Plug-and-play task abstractions and registry for NanoHeuristic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskEvalResult:
    """Result of evaluating a heuristic solution on one split ('id' or 'ood')."""

    task_name: str
    split: str
    score: float = 0.0
    per_seed_scores: list[float] = field(default_factory=list)
    latency_ms: float = 0.0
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
    """Self-contained downstream task specification.

    Tracks:
      - `dex`: Embodied & Dexterous Manipulation (`dex_inhand_rotate`, `dex_tactile_grasp`, `dex_pusht`, `dex_bimanual_handover`)
      - `classic`: Classic Cross-Domain HL (`control_pendulum`, `vision_shapetex`, `game_hexgrid`, `plan_logistics`)
    """

    name: str = ""
    track: str = "classic"  # "dex" or "classic"
    domain: str = ""
    policy_class: str = "Policy"
    target_latency_ms: float = 1.0
    interface_hint: str = ""
    kit: str = ""

    def get_policy_cls(self, module: Any) -> tuple[Any | None, TaskEvalResult | None]:
        cls = getattr(module, self.policy_class, None)
        if cls is None:
            return None, TaskEvalResult(self.name, "id", error=f"Missing class `{self.policy_class}`")
        return cls, None

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        raise NotImplementedError


TASK_REGISTRY: dict[str, BaseTask] = {}


def register_task(cls: type[BaseTask]) -> type[BaseTask]:
    instance = cls()
    TASK_REGISTRY[instance.name] = instance
    return cls


def tasks_for_track(track: str = "all") -> list[str]:
    if track == "all":
        return list(TASK_REGISTRY)
    return [k for k, t in TASK_REGISTRY.items() if t.track == track]
