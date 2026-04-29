"""Quick Open3D load smoke test for PLY files under data/raw/PointCloudModel/."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import open3d as o3d


def pointcloud_root() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "raw" / "PointCloudModel"


def main() -> int:
    root = pointcloud_root()
    if not root.is_dir():
        print(f"Missing folder: {root}", file=sys.stderr)
        return 1

    files = sorted(
        {p.resolve(): p for p in root.glob("*.ply")}.values(),
        key=lambda p: p.name.lower(),
    )
    print(f"Found {len(files)} PLY file(s) under {root}\n", flush=True)

    for p in files:
        rel = p.relative_to(root.parents[2])
        try:
            print(f"Loading {rel} ...", flush=True)
            pc = o3d.io.read_point_cloud(str(p))
            n = len(pc.points)
            if n == 0:
                print("  EMPTY\n", flush=True)
                continue
            pts = np.asarray(pc.points)
            mn = pts.min(axis=0)
            mx = pts.max(axis=0)
            print(
                f"  points={n:,}  normals={pc.has_normals()}  "
                f"bbox_min=({mn[0]:.4f},{mn[1]:.4f},{mn[2]:.4f}) "
                f"bbox_max=({mx[0]:.4f},{mx[1]:.4f},{mx[2]:.4f})\n",
                flush=True,
            )
        except Exception as e:
            print(f"  ERROR: {e}\n", flush=True)

    for t in sorted(root.glob("*.txt")):
        print(f"[TXT] {t.name}  bytes={t.stat().st_size:,} (skipped, not PLY)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
