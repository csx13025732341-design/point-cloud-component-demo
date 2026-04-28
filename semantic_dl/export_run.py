from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from semantic_dl.constants import TEST_PLY_REL_PATHS, TRAINING_PLY_REL_PATHS
from semantic_dl.io_ply import save_colored_ply


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def export_semantic_run(
    output_dir: str | Path,
    *,
    xyz: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    class_rgb: list[tuple[int, int, int]],
    meta_extra: dict[str, Any] | None = None,
) -> None:
    """Write colored PLY, per-point labels, and meta.json under output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(xyz, dtype=np.float32, copy=False)
    lab = np.asarray(labels, dtype=np.int64, copy=False)
    if lab.shape[0] != pts.shape[0]:
        raise ValueError("labels length must match xyz rows")

    pal = np.asarray(class_rgb, dtype=np.uint8)
    if lab.min() < 0 or lab.max() >= pal.shape[0]:
        raise ValueError("labels out of range for class_rgb")
    rgb_uint8 = pal[lab]

    save_colored_ply(out / "colored_semantic.ply", pts, rgb_uint8)
    np.save(out / "labels.npy", lab.astype(np.int32, copy=False))

    meta: dict[str, Any] = {
        "class_names": list(class_names),
        "class_rgb": [list(t) for t in class_rgb],
        "TRAINING_PLY_REL_PATHS": list(TRAINING_PLY_REL_PATHS),
        "TEST_PLY_REL_PATHS": list(TEST_PLY_REL_PATHS),
    }
    gh = _git_head()
    if gh is not None:
        meta["git_commit"] = gh
    if meta_extra:
        meta.update(meta_extra)

    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
