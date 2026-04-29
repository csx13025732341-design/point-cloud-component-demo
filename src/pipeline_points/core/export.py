from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from pipeline_points.core.io_ply import save_colored_ply
from pipeline_points.core.paths import repo_root


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root(),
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
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(xyz, dtype=np.float32)
    lab = np.asarray(labels, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    if lab.shape != (pts.shape[0],):
        raise ValueError("labels length must match xyz rows")
    if len(class_names) != len(class_rgb):
        raise ValueError("class_names length must match class_rgb length")

    pal = np.asarray(class_rgb)
    if pal.ndim != 2 or pal.shape[1] != 3:
        raise ValueError("class_rgb must be shaped (C, 3)")
    if lab.size and (lab.min() < 0 or lab.max() >= pal.shape[0]):
        raise ValueError("labels out of range for class_rgb")

    save_colored_ply(out / "colored_semantic.ply", pts, pal[lab])
    np.save(out / "labels.npy", lab.astype(np.int32, copy=False))

    meta: dict[str, Any] = {
        "class_names": list(class_names),
        "class_rgb": [list(t) for t in class_rgb],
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
