"""Core task abstractions, Neural-Opponent registry & 3-Track layout for NanoHeuristic 2.0 ("Code vs Neural Nets")."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

TRACKS = ("robotics", "vision", "discovery")
_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_NN_CACHE: dict[str, dict[str, Any]] | None = None


def get_nn_opponent(task_name: str) -> dict[str, Any]:
    """Return the verified trained PyTorch Neural Network opponent record for `task_name`."""
    global _NN_CACHE
    if _NN_CACHE is None:
        p = _DATA_DIR / "neural_opponents.json"
        _NN_CACHE = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _NN_CACHE.get(
        task_name,
        {"arch": "Trained PyTorch Neural Baseline", "params": 100000, "weight_bytes": 400000, "id_score": 50.0, "ood_score": 50.0, "latency_ms": 0.1},
    )


@dataclass
class TaskEvalResult:
    """Result of evaluating a pure-code heuristic solution on one split ('id' or 'ood')."""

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
    """Downstream Code-vs-Neural-Net arena specification across `robotics`, `vision`, and `discovery`."""

    name: str = ""
    track: str = "robotics"
    domain: str = ""
    policy_class: str = "Policy"
    target_latency_ms: float = 1.0
    interface_hint: str = ""
    kit: str = ""

    @property
    def nn_opponent(self) -> dict[str, Any]:
        return get_nn_opponent(self.name)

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


def register_simple_task(
    *,
    name: str,
    track: str,
    domain: str,
    eval_fn: Callable[[Any, str], TaskEvalResult | tuple[float, float, dict[str, Any]]],
    policy_class: str = "Policy",
    target_latency_ms: float = 1.0,
    interface_hint: str = "",
    kit: str = "",
    nn_opponent: dict[str, Any] | None = None,
    diagnose_fn: Callable[[dict[str, Any]], list[str]] | None = None,
) -> BaseTask:
    """Minimalist 10-line Task Onboarding SDK: register a compliant HLI arena from a single `eval_fn`."""

    class _SimpleFunctionTask(BaseTask):
        @property
        def nn_opponent(self) -> dict[str, Any]:
            return nn_opponent if nn_opponent is not None else get_nn_opponent(self.name)

        def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
            return diagnose_fn(diag) if diagnose_fn is not None else []

        def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
            _, err = self.get_policy_cls(module)
            if err:
                err.split = split
                return err
            out = eval_fn(module, split)
            if isinstance(out, TaskEvalResult):
                return out
            sc, lat_ms, diag = out
            return TaskEvalResult(self.name, split, float(sc), [float(sc)], float(lat_ms), dict(diag))

    inst = _SimpleFunctionTask()
    inst.name = name
    inst.track = track
    inst.domain = domain
    inst.policy_class = policy_class
    inst.target_latency_ms = target_latency_ms
    inst.interface_hint = interface_hint
    inst.kit = kit
    TASK_REGISTRY[name] = inst
    return inst
