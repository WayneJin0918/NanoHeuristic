"""16-Arena Grand-Slam Code-vs-Neural-Net Heuristic Learning Suite across 3 Real Tracks (`robotics`, `vision`, `discovery`)."""

from nanoheuristic.tasks import discovery_real as _disc
from nanoheuristic.tasks import robotics_3d as _rob
from nanoheuristic.tasks import vision_real as _vis
from nanoheuristic.tasks._base import (
    TASK_REGISTRY,
    TRACKS,
    BaseTask,
    TaskEvalResult,
    get_nn_opponent,
    register_simple_task,
    register_task,
    tasks_for_track,
)

__all__ = [
    "BaseTask",
    "TASK_REGISTRY",
    "TRACKS",
    "TaskEvalResult",
    "get_nn_opponent",
    "register_simple_task",
    "register_task",
    "tasks_for_track",
]
