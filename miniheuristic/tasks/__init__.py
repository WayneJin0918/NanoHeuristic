"""Downstream task suite for MiniHeuristic (registered in canonical benchmark order)."""

from miniheuristic.tasks import control_pendulum as _t1  # noqa: F401
from miniheuristic.tasks import vision_shapetex as _t2  # noqa: F401
from miniheuristic.tasks import game_hexgrid as _t3  # noqa: F401
from miniheuristic.tasks import plan_logistics as _t4  # noqa: F401, I001
from miniheuristic.tasks._base import TASK_REGISTRY, BaseTask, TaskEvalResult, register_task

__all__ = ["BaseTask", "TASK_REGISTRY", "TaskEvalResult", "register_task"]
