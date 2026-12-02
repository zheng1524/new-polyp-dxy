"""Display frozen A HERO, both frozen cameras and the target-video Ring CAD."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


TASK = Path(__file__).resolve().parents[1]
paths = json.loads(Path(os.environ.get("HERO_SCENE_PATHS", TASK / "config/paths.example.json")).read_text())
CASES = {"Ip20_R10_005": "005", "Is48_R5": "004"}


def draw(case, target_video):
    folder = (Path(paths["task21_cache"]) / "experiments/TASK-021-MULTI-HERO-HEAD-REFINEMENT/run" / case)
    selected = json.loads((folder / "registration/SELECTED.json").read_text())
    assert selected[1]["video"].endswith("_" + target_video)
    surface = np.load(folder / "AB_SURFACE.npz")
    cameras = np.load(folder / "AB_CAMERAS.npz")["C"]
    ring = np.load(folder / f"RING_{target_video}.npz")
    face_ids = np.flatnonzero(surface["face_source"] == 0)
    vertices = surface["V"][np.unique(surface["F"][face_ids])]
    cad = ring["V"]
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    stride = max(1, len(vertices) // 18000)
    points = vertices[::stride]
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=.35, c="#db7966", alpha=.35,
               label="A trusted HERO visible surface", rasterized=True)
    ax.scatter(cad[:, 0], cad[:, 1], cad[:, 2], s=.8, c="black", alpha=.55,
               label=f"target {target_video} Ring CAD", rasterized=True)
    colors = ("#2166ac", "#2d9b65")
    for i, (pose, color) in enumerate(zip(cameras, colors)):
        center = pose[:3, 3]
        forward = pose[:3, 2]
        ax.scatter(*center, s=130, c=color, marker="^", label=f"{selected[i]['label']} camera")
        ax.quiver(*center, *(forward * 5), color=color, linewidth=2, arrow_length_ratio=.18)
        ax.text(*(center + forward * 6), selected[i]["label"], color=color, fontsize=12)
    combined = np.concatenate((points, cad, cameras[:, :3, 3]))
    lo = combined.min(axis=0)
    hi = combined.max(axis=0)
    center = (lo + hi) / 2
    radius = max(hi - lo) * .57
    for setter, c in ((ax.set_xlim, center[0]), (ax.set_ylim, center[1]), (ax.set_zlim, center[2])):
        setter(c - radius, c + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=-65)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title(f"{case}: frozen common coordinates; target Ring {target_video}\n"
                 "A surface, A/B cameras and CAD are display geometry", fontsize=14)
    ax.legend(loc="upper left", fontsize=9)
    dest = TASK / "figures/spatial" / (case + ".png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(dest)


if __name__ == "__main__":
    for case, target_video in CASES.items():
        draw(case, target_video)
