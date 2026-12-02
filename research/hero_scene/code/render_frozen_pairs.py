"""Render five frozen A->B HERO pairs with the unchanged reprojection kernel."""
from __future__ import annotations

import hashlib
import json
import os
import argparse
import sys
import types
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image


TASK = Path(__file__).resolve().parents[1]
PATHS = json.loads(Path(os.environ.get("HERO_SCENE_PATHS", TASK / "config/paths.example.json")).read_text())
ROOT = Path(PATHS["source_repo"])
KERNEL = (ROOT / "src/ring_first_3d/mainline/lineage/experiments"
          / "TASK-VIEW-OBSERVABILITY-GT-EVAL-001/code")
sys.path.insert(0, str(KERNEL))
sys.path.insert(0, str(ROOT / "src/ring_first_3d/mainline/frozen_registry"))
sys.path.insert(0, str(ROOT / "src"))
import reprojection as original  # noqa: E402
from ring_first_3d.mainline.native import _clean_kernels  # noqa: E402
from ring_first_3d.mainline.native.geometry import native_rgb_labels, unproject  # noqa: E402


TASK21 = Path(PATHS["task21_cache"])
TASK22 = Path(PATHS["task22_cache"])
OVERLAY_REFERENCE = Path(PATHS["overlay_reference"])
CLEANING_PROTOCOL = ROOT / "src/ring_first_3d/mainline/native/cleaning_protocol.json"
CASES = {
    "Ip20_R10_005": TASK21 / "experiments/TASK-021-MULTI-HERO-HEAD-REFINEMENT/run/Ip20_R10_005",
    "IIa14_R5": TASK22 / "experiments/TASK-023B-FAST-STAGED-UPDATE/head_inputs/IIa14_R5",
    "Is48_R5": TASK21 / "experiments/TASK-021-MULTI-HERO-HEAD-REFINEMENT/run/Is48_R5",
    "Ip62_R5": TASK22 / "experiments/TASK-023B-FAST-STAGED-UPDATE/head_inputs/Ip62_R5",
    "Ip56_R10_004": TASK22 / "experiments/TASK-023B-FAST-STAGED-UPDATE/head_inputs/Ip56_R10_004",
}
HISTORICAL_CHECK = {
    "Ip20_R10_005": (("005", 94), ("005", 703)),
    "Is48_R5": (("005", 507), ("004", 378)),
}
NOTES = {
    "Ip20_R10_005": "A/B HERO share 3 parent frames: 005/234, 005/375, 005/703.",
    "IIa14_R5": "Flat lesion; selected pair retained from registration/SELECTED.json.",
    "Is48_R5": "Cross-video projection; visible surface only. Height underestimation is a prior observation.",
    "Ip62_R5": "Wide-view pair selected from frozen A/B cameras (49.93 deg optical-axis angle).",
    "Ip56_R10_004": "Wide-view pair selected from frozen A/B cameras (27.33 deg optical-axis angle).",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def source_surface(surface, index):
    face_ids = np.flatnonzero(surface["face_source"] == index)
    faces = surface["F"][face_ids]
    vertex_ids, compact = np.unique(faces, return_inverse=True)
    assert np.all(surface["vertex_source"][vertex_ids] == index)
    return (surface["V"][vertex_ids], compact.reshape(-1, 3),
            surface["original_vertex_id"][vertex_ids])


def frame_for(frames, selected):
    rows = [f for f in frames if f["case"] == selected["video"]
            and int(f["id"].rsplit("_", 1)[1]) == selected["target_raw"]]
    assert len(rows) == 1, selected["source_id"]
    return rows[0]


@lru_cache(None)
def cad_scene(path_string):
    ring = np.load(path_string, allow_pickle=False)
    scene = original.o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(original.o3d.core.Tensor(ring["V"].astype(np.float32)),
                        original.o3d.core.Tensor(ring["F"].astype(np.uint32)))
    return scene


# Only the CAD asset lookup changes. The original render() and evaluate() stay intact.
original.cad_scene = cad_scene


def prepare(case, folder, selected, frames, surface, cameras, index, hashes):
    record = selected[index]
    pool_path = folder / record["file"]
    assert sha(pool_path) == record["sha256"]
    pool = np.load(pool_path, allow_pickle=False)
    frame = frame_for(frames, record)
    rgb_path, mask_path = Path(frame["RGB"]), Path(frame["Mask"])
    assert sha(rgb_path) == frame["RGB_sha256"]
    assert sha(mask_path) == frame["Mask_sha256"]
    assert np.allclose(cameras[index], pool["C"], atol=1e-10, rtol=0)
    assert np.allclose(cameras[index], frame["C"], atol=1e-10, rtol=0)
    vertices, faces, original_ids = source_surface(surface, index)
    order = np.argsort(pool["original_vertex_id"])
    mapped = order[np.searchsorted(pool["original_vertex_id"][order], original_ids)]
    assert np.array_equal(pool["original_vertex_id"][mapped], original_ids)
    assert np.max(np.abs(pool["V"][mapped] - vertices)) < 1e-9
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    labels = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    assert rgb.shape == (360, 640, 3) and labels.shape == (360, 640)
    uv, depth = original.vis.project_camera(vertices, np.asarray(frame["K"]), cameras[index])
    assert np.all(np.isfinite(uv)) and np.all(depth > 0)
    assert np.all((uv[:, 0] >= 0) & (uv[:, 0] < 639)
                  & (uv[:, 1] >= 0) & (uv[:, 1] < 359))
    colors = cv2.remap(rgb, uv[:, 0].astype(np.float32).reshape(-1, 1),
                       uv[:, 1].astype(np.float32).reshape(-1, 1),
                       cv2.INTER_LINEAR).reshape(-1, 3)
    raw_mesh = Path(record["meta"]["source"]["raw_mesh"])
    assert sha(raw_mesh) == record["meta"]["source"]["raw_mesh_sha256"]
    raw_colors = trimesh.load(raw_mesh, process=False).visual.vertex_colors[original_ids, :3]
    assert np.array_equal(colors, raw_colors), "Source RGB mapping differs from frozen vertex RGB"
    ring_path = folder / ("RING_" + record["video"].rsplit("_", 1)[1] + ".npz")
    assert ring_path.is_file()
    for path in (pool_path, rgb_path, mask_path, raw_mesh, ring_path):
        hashes[str(path)] = sha(path)
    return dict(record=record, frame=frame, V=vertices, F=faces, C=colors / 255.,
                rgb=rgb, labels=labels, K=np.asarray(frame["K"]),
                pose=cameras[index], ring=str(ring_path))


def project(source, target):
    return original.render(source["V"], source["F"], source["C"], target["K"],
                           target["pose"], np.eye(4), target["ring"])


def score(prediction, target):
    metrics, mae, common = original.evaluate(prediction, target["rgb"], target["labels"])
    metrics["RGB_status"] = ("EVALUABLE_ON_COMMON_PIXELS" if metrics["common_pixels"]
                             else "NOT_EVALUABLE_NO_COMMON_PIXELS")
    return metrics, mae, common


def dense_background(a, b, polyp_pred, folder, hashes):
    """Display-only native HERO background grid; B Mask clips background in B polyp."""
    record = a["record"]
    source = record["meta"]["source"]
    native_path = Path(source["native_depth"])
    assert sha(native_path) == source["native_sha256"]
    hashes[str(native_path)] = source["native_sha256"]
    hashes[str(CLEANING_PROTOCOL)] = sha(CLEANING_PROTOCOL)
    native = np.load(native_path, allow_pickle=False)
    z = native["depth_mm"]
    assert z.shape == (352, 640) and np.isfinite(z).all() and np.all(z > 0)
    local_pose = native["c2w"][int(native["reference"])]
    local_to_common = np.asarray(source["T_local_to_common"])
    assert np.allclose(local_to_common @ local_pose, a["pose"], atol=1e-10, rtol=0)
    rgb_native, labels_native, Kn = native_rgb_labels(a["rgb"], a["labels"], a["K"])
    assert np.allclose(Kn, native["K_index_native"], atol=1e-10, rtol=0)
    assert np.allclose(a["K"], native["K_full"], atol=1e-10, rtol=0)

    # The released 192 points are exact members of this dense native depth grid.
    sample_path = folder / "A_BACKGROUND.npz"
    hashes[str(sample_path)] = sha(sample_path)
    samples = np.load(sample_path, allow_pickle=False)["P"]
    assert samples.shape == (192, 3)
    sample_uv, sample_z = original.vis.project_camera(samples, Kn, a["pose"])
    sample_xy = np.rint(sample_uv).astype(int)
    assert np.max(np.abs(sample_uv - sample_xy)) < 1e-8
    assert np.max(np.abs(sample_z - z[sample_xy[:, 1], sample_xy[:, 0]])) < 1e-8
    assert np.all(labels_native[sample_xy[:, 1], sample_xy[:, 0]] == 0)

    # Reuse the frozen native grid builder: its label==1 input means "keep".
    native_grid = types.FunctionType(_clean_kernels.native_grid.__code__,
                                     {"np": np, "unproject": unproject}, "native_grid")
    vertices, faces, uv, _ = native_grid(z, (labels_native == 0).astype(np.uint8), Kn, a["pose"])
    threshold = float(read(CLEANING_PROTOCOL)["thresholds"]["native_depth_jump_mm"])
    vertex_depth = z[uv[:, 1], uv[:, 0]]
    faces = faces[np.ptp(vertex_depth[faces], axis=1) <= threshold]
    colors = rgb_native[uv[:, 1], uv[:, 0]] / 255.
    bg_pred = original.render(vertices, faces, colors, b["K"], b["pose"], np.eye(4), b["ring"])
    candidate = bg_pred["valid"] & ~polyp_pred["valid"]
    target_polyp = b["labels"] == 1
    display = candidate & ~target_polyp
    cad_depth = polyp_pred["known_CAD_z_mm"]
    assert np.array_equal(cad_depth, bg_pred["known_CAD_z_mm"])
    front_tissue_depth = np.minimum(polyp_pred["z_mm"], bg_pred["z_mm"])
    cad_visible = np.isfinite(cad_depth) & (cad_depth <= front_tissue_depth + .002)
    stats = dict(source="FROZEN_A_HERO_NATIVE_DEPTH", native_depth_sha256=source["native_sha256"],
                 native_background_pixels=int((labels_native == 0).sum()),
                 background_vertices=int(len(vertices)), background_faces=int(len(faces)),
                 native_depth_jump_limit_mm=threshold,
                 projected_background_pixels=int(bg_pred["valid"].sum()),
                 candidate_pixels_excluding_A_polyp=int(candidate.sum()),
                 B_polyp_pixels_clipped_for_display=int((candidate & target_polyp).sum()),
                 displayed_background_pixels=int(display.sum()),
                 visible_B_Ring_CAD_pixels=int(cad_visible.sum()),
                 status="DISPLAY_ONLY; B_MASK_CLIPS_BACKGROUND_IN_TARGET_POLYP; NOT_IN_A_TO_B_METRICS")
    return dict(rgb=bg_pred["RGBA"][:, :, :3] / 255., valid=display,
                cad_visible=cad_visible, stats=stats)


def figure(case, a, b, pred, metrics, mae, common, background, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    valid = pred["valid"]
    neutral = original.neutral(pred["RGBA"])
    neutral[background["valid"]] = background["rgb"][background["valid"]]
    neutral[background["cad_visible"]] = 0.
    overlay = b["rgb"].astype(float) / 255.
    overlay[background["valid"]] = .5 * overlay[background["valid"]] + .5 * background["rgb"][background["valid"]]
    overlay[valid] = .5 * overlay[valid] + .5 * pred["RGBA"][valid, :3] / 255.
    polyp = b["labels"] == 1
    support = np.full((360, 640, 3), .82)
    support[polyp & ~valid] = [1., .75, .06]
    support[valid & ~polyp] = [.9, .12, .17]
    support[common] = [.05, .67, .35]
    differences = np.where(common, mae, np.nan)
    fig, axes = plt.subplots(2, 3, figsize=(18, 8.3), facecolor="white")
    panels = [a["rgb"], b["rgb"], neutral, overlay, support, differences]
    titles = ["A: real source frame", "B: real target frame",
              "A→B: triangles + A background + black Ring CAD", "B / A→B 50% overlay + background",
              "Green common / yellow uncovered / red outside", "RGB MAE on common pixels only"]
    for ax, image, title in zip(axes.flat, panels, titles):
        if title.startswith("RGB MAE"):
            ax.imshow(image, cmap="magma", vmin=0, vmax=80)
            ax.set_facecolor("#cccccc")
        else:
            ax.imshow(image, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    z = pred["z_mm"][valid]
    z = z[np.isfinite(z)]
    scale_px = 5. * b["K"][0, 0] / np.median(z) if len(z) else np.nan
    if np.isfinite(scale_px):
        for ax in (axes[0, 1], axes[0, 2], axes[1, 0]):
            ax.plot([25, 25 + scale_px], [337, 337], color="white", lw=4)
            ax.plot([25, 25 + scale_px], [337, 337], color="black", lw=2)
            ax.text(25, 326, "5 mm at median Z", color="black", fontsize=9,
                    bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
    pair = (f"{a['record']['video'].rsplit('_', 1)[1]}/{a['record']['target_raw']} → "
            f"{b['record']['video'].rsplit('_', 1)[1]}/{b['record']['target_raw']}")
    baseline = float(np.linalg.norm(a["pose"][:3, 3] - b["pose"][:3, 3]))
    axis_a, axis_b = a["pose"][:3, 2], b["pose"][:3, 2]
    angle = float(np.degrees(np.arccos(np.clip(axis_a @ axis_b, -1., 1.))))
    cov = metrics["target_coverage"]
    cov_text = "NaN" if cov is None else f"{cov:.1%}"
    error = metrics["RGB_MAE_0_255"]
    error_text = "NaN / NOT_EVALUABLE" if error is None else f"{error:.2f}/255"
    fig.suptitle(f"{case} | {pair} | frozen HERO A→B | baseline {baseline:.2f} mm, axis {angle:.2f}°", fontsize=16)
    fig.text(.035, .055, f"Target coverage: {metrics['common_pixels']}/{metrics['target_Polyp_pixels']} = {cov_text}; "
             f"RGB MAE: {error_text}; predicted outside target: "
             f"{metrics['predicted_outside_target_pixels']}/{metrics['prediction_valid_pixels']}", fontsize=11)
    fig.text(.035, .024, NOTES[case] + f" A HERO background: {background['stats']['displayed_background_pixels']} px; "
             f"visible B Ring CAD: {background['stats']['visible_B_Ring_CAD_pixels']} px in black. "
             "B Mask clips background in target polyp; no GT/target depth.", fontsize=9)
    fig.subplots_adjust(top=.88, bottom=.13, left=.02, right=.99, wspace=.06, hspace=.17)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    plt.close(fig)
    return scale_px


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    outputs = []
    for case, folder in CASES.items():
        if case not in args.cases:
            continue
        selected_path = folder / "registration/SELECTED.json"
        selected = read(selected_path)
        assert len(selected) == 2 and [r["label"] for r in selected] == ["A", "B"]
        if case in HISTORICAL_CHECK:
            actual = tuple((r["video"].rsplit("_", 1)[1], r["target_raw"]) for r in selected)
            assert actual == HISTORICAL_CHECK[case], (case, actual)
        hashes = {}
        hashes[str(KERNEL / "reprojection.py")] = sha(KERNEL / "reprojection.py")
        hashes[str(OVERLAY_REFERENCE)] = sha(OVERLAY_REFERENCE)
        for name in ("registration/SELECTED.json", "AB_SURFACE.npz", "AB_CAMERAS.npz", "FRAMES.json"):
            hashes[str(folder / name)] = sha(folder / name)
        if folder.is_relative_to(TASK21):
            freeze_path = TASK21 / "experiments/TASK-021-MULTI-HERO-HEAD-REFINEMENT/run/SURFACE_FREEZE.json"
            frozen = read(freeze_path)["files"]
            for path_string, digest in list(hashes.items()):
                path = Path(path_string)
                if path.is_relative_to(freeze_path.parent):
                    assert frozen[str(path.relative_to(freeze_path.parent))] == digest, path
            hashes[str(freeze_path)] = sha(freeze_path)
        frames = read(folder / "FRAMES.json")
        surface = np.load(folder / "AB_SURFACE.npz", allow_pickle=False)
        cameras = np.load(folder / "AB_CAMERAS.npz", allow_pickle=False)["C"]
        a = prepare(case, folder, selected, frames, surface, cameras, 0, hashes)
        b = prepare(case, folder, selected, frames, surface, cameras, 1, hashes)
        if folder.is_relative_to(TASK21):
            for path_string, digest in hashes.items():
                path = Path(path_string)
                if path != freeze_path and path.is_relative_to(freeze_path.parent):
                    assert frozen[str(path.relative_to(freeze_path.parent))] == digest, path
        self_checks = {}
        for label, source in (("A_to_A", a), ("B_to_B", b)):
            self_pred = project(source, source)
            self_metrics, _, _ = score(self_pred, source)
            self_checks[label] = self_metrics
            if self_metrics["common_pixels"] == 0:
                raise RuntimeError(f"{case} {label}: no self projection support; A→B not run")
        prediction = project(a, b)
        metrics, mae, common = score(prediction, b)
        background = dense_background(a, b, prediction, folder, hashes)
        if folder.is_relative_to(TASK21):
            sample_path = folder / "A_BACKGROUND.npz"
            assert frozen[str(sample_path.relative_to(freeze_path.parent))] == hashes[str(sample_path)]
        baseline = float(np.linalg.norm(a["pose"][:3, 3] - b["pose"][:3, 3]))
        axis_a, axis_b = a["pose"][:3, 2], b["pose"][:3, 2]
        angle = float(np.degrees(np.arccos(np.clip(axis_a @ axis_b, -1., 1.))))
        output = TASK / "figures/replay" / (case + ".png")
        scale = figure(case, a, b, prediction, metrics, mae, common, background, output)
        row = dict(case=case, A_source_id=a["record"]["source_id"],
                   B_source_id=b["record"]["source_id"],
                   A_video=a["record"]["video"], A_raw=a["record"]["target_raw"],
                   B_video=b["record"]["video"], B_raw=b["record"]["target_raw"],
                   A_parent_frames=a["record"]["parents"], B_parent_frames=b["record"]["parents"],
                   shared_parent_frames=sorted(set(map(tuple, a["record"]["parents"]))
                                               & set(map(tuple, b["record"]["parents"]))),
                   source_mesh="AB_SURFACE.npz face_source==0", target_self_mesh="AB_SURFACE.npz face_source==1",
                   transform="IDENTITY_ALREADY_COMMON_COORDINATES", self_checks=self_checks,
                   A_to_B=metrics, camera_baseline_mm=baseline, optical_axis_angle_deg=angle,
                   background_display=background["stats"],
                   scale_5mm_at_median_Z_pixels=None if not np.isfinite(scale) else float(scale),
                   GT_status="NOT_USED", independent_target_depth="NOT_EVALUABLE_NO_INDEPENDENT_TARGET_DEPTH",
                   source_hashes=hashes, figure=str(output.relative_to(TASK)), figure_sha256=sha(output))
        outputs.append(row)
        print(case, "self", self_checks["A_to_A"]["target_coverage"],
              self_checks["B_to_B"]["target_coverage"], "A→B", metrics["target_coverage"], flush=True)
    path = TASK / "results/LOCAL_REPLAY.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
