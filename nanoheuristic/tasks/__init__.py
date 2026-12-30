"""16-Task Panoramic Heuristic Learning Suite across 4 Tracks (`dex`, `vision`, `ml_opt`, `ctrl_game`)."""

from nanoheuristic.tasks import ctrl_game as _cg
from nanoheuristic.tasks import ml_opt as _ml
from nanoheuristic.tasks import mujoco_dex as _dex
from nanoheuristic.tasks import vision_cv as _cv
from nanoheuristic.tasks._base import (
    TASK_REGISTRY,
    TRACKS,
    BaseTask,
    TaskEvalResult,
    register_task,
    tasks_for_track,
)

__all__ = ["BaseTask", "TASK_REGISTRY", "TRACKS", "TaskEvalResult", "register_task", "tasks_for_track"]
