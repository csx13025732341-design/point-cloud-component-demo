from __future__ import annotations

from typing import Final

CLASS_NAMES: Final[list[str]] = ["pipe", "flange", "elbow", "unknown"]
CLASS_PIPE: Final[int] = 0
CLASS_FLANGE: Final[int] = 1
CLASS_ELBOW: Final[int] = 2
CLASS_UNKNOWN: Final[int] = 3

# RGB 0-255 per spec
CLASS_RGB: Final[list[tuple[int, int, int]]] = [
    (0, 120, 255),
    (255, 60, 60),
    (60, 200, 80),
    (160, 160, 160),
]

TRAINING_PLY_REL_PATHS: Final[list[str]] = [
    "PointCloudModel/弯头1 - Cloud.ply",
    "PointCloudModel/弯头2- Cloud.ply",
    "PointCloudModel/弯头3- Cloud.ply",
    "PointCloudModel/法兰1 - Cloud.ply",
    "PointCloudModel/法兰2 - Cloud.ply",
    "PointCloudModel/法兰3 - Cloud.ply",
    "PointCloudModel/直管1 - Cloud.ply",
    "PointCloudModel/直管2 - Cloud.ply",
    "PointCloudModel/直管3 - Cloud.ply",
]

TRAINING_LABELS: Final[list[int]] = [
    CLASS_ELBOW,
    CLASS_ELBOW,
    CLASS_ELBOW,
    CLASS_FLANGE,
    CLASS_FLANGE,
    CLASS_FLANGE,
    CLASS_PIPE,
    CLASS_PIPE,
    CLASS_PIPE,
]

TEST_PLY_REL_PATHS: Final[list[str]] = [
    "PointCloudModel/01.ply",
    "PointCloudModel/03.ply",
    "PointCloudModel/guan1 - Cloud.ply",
]

# Default hold-out for val loss (one per structural family)
VAL_HOLDOUT_REL_PATHS: Final[list[str]] = [
    "PointCloudModel/法兰3 - Cloud.ply",
    "PointCloudModel/弯头3- Cloud.ply",
    "PointCloudModel/直管3 - Cloud.ply",
]
