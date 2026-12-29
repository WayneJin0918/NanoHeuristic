"""Task registry for MiniHeuristic."""

from __future__ import annotations

from miniheuristic.tasks.base import BaseTask, TaskEvalResult
from miniheuristic.tasks.control_pendulum import ControlPendulumTask
from miniheuristic.tasks.game_hexgrid import GameHexGridTask
from miniheuristic.tasks.plan_logistics import PlanGridLogisticsTask
from miniheuristic.tasks.vision_shapetex import VisionShapeTexTask

TASK_REGISTRY: dict[str, BaseTask] = {
    "control_pendulum": ControlPendulumTask(),
    "vision_shapetex": VisionShapeTexTask(),
    "game_hexgrid": GameHexGridTask(),
    "plan_logistics": PlanGridLogisticsTask(),
}

__all__ = [
    "BaseTask",
    "TaskEvalResult",
    "ControlPendulumTask",
    "VisionShapeTexTask",
    "GameHexGridTask",
    "PlanGridLogisticsTask",
    "TASK_REGISTRY",
]
