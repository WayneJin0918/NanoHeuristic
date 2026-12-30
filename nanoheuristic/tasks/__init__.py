"""Downstream task suite for NanoHeuristic (4 Dexterous/Embodied + 4 Classic HL tasks)."""

# Track 1: Embodied & Dexterous Manipulation (`dex`)
from nanoheuristic.tasks import dex_inhand_rotate as _d1
from nanoheuristic.tasks import dex_tactile_grasp as _d2
from nanoheuristic.tasks import dex_pusht as _d3
from nanoheuristic.tasks import dex_bimanual_handover as _d4

# Track 2: Classic Cross-Domain Heuristic Learning (`classic`)
from nanoheuristic.tasks import control_pendulum as _c1
from nanoheuristic.tasks import vision_shapetex as _c2
from nanoheuristic.tasks import game_hexgrid as _c3
from nanoheuristic.tasks import plan_logistics as _c4
from nanoheuristic.tasks._base import (
    TASK_REGISTRY,
    BaseTask,
    TaskEvalResult,
    register_task,
    tasks_for_track,
)

__all__ = ["BaseTask", "TASK_REGISTRY", "TaskEvalResult", "register_task", "tasks_for_track"]
