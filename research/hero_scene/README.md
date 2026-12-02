# HERO visible-surface scene mainline — independent migration audit

This directory is a **reference-Ring-constrained visualization of the visible polyp surface**. It contains the frozen five-pair A→B gallery, the 39-group base-normal height comparison, runnable audit/render adapters, and a short historical body/stalk appendix. It does not claim complete-polyp reconstruction or deployment pose accuracy. All lengths are **mm**; image coverage is in target pixels. Source repository: [`zheng1524/ring-first-3d`](https://github.com/zheng1524/ring-first-3d).

## Actual flow and composition table

| Stage | Verified entry and status | Input → output / downstream reader | Coordinates and units |
| --- | --- | --- | --- |
| Video → Ring-First cameras → HERO native depth/mesh | R1 actual `python -m ring_first_3d.v6_raw.full_run run --config …/FULL_RUN.json`, execution [`29874fe61`](https://github.com/zheng1524/ring-first-3d/commit/29874fe61f59c429fb83d2377ab707c847992ef8); [launch command](provenance/R1_LAUNCH.json), [executed config](provenance/R1_EXECUTED_FULL_RUN.json) and [terminal receipt](provenance/UPSTREAM_TERMINAL.json) | Raw video, Mask, Ring-size/CAD, segmentation, target/support frames → c2w/K, native depth, metric PLY, trusted original faces. M4 reads the R1 run and manifest; A→B later reads native depth and original PLY. | Per-video LOCAL c2w/mesh, mm; native depth 352×640, RGB/Mask 360×640. |
| Video registration / frozen qualified faces | `TASK-V6-R1-M4-REGISTRATION-MAINLINE-002/run.sh --resume`, [`80d00ad35`](https://github.com/zheng1524/ring-first-3d/commit/80d00ad3530abfd782e27a2c1981a272bf9739e); `GROUP_INDEX.json → GROUP.json`, `code/consume.py::load_source` | R1 sources and cameras → 27 qualified two-video common groups, eight single-video fallback groups, 4 no-output groups. BASE-FIRST-003 and later frozen A/B preparation read this interface. | One rigid scale-1 `T_local_to_common` per video; mesh vertices, c2w and internal landmarks are exported in COMMON mm. Do **not** apply T again. Single-video groups have LOCAL anchored fallback, not an invented cross-video pose. |
| Base-normal evidence and bounded relative HERO correction | `TASK-V6-R1-BASE-FIRST-HERO-ALIGNMENT-003/code/batch003.py`, [`01561e914`](https://github.com/zheng1524/ring-first-3d/commit/01561e9144447205ae9598b61733146006326ed6); `ALIGNED_INITIALIZATION_INDEX.json`, `code/consume003.py` | M4 trusted surfaces, earlier BODY-INIT-002 base/working body and real overlap evidence → fixed base plane/normal, per-source bounded axial bias and corrected trusted faces. Height reads all eligible corrected sources; historical head/body experiments also depend on this output. | Existing LOCAL/COMMON transform remains rigid and singular; axial bias is along each reference camera ray. Plane normal defines height direction, not a known true base position. mm. |
| Frozen visible A/B scene | `TASK-021-MULTI-HERO-HEAD-REFINEMENT/run/{case}` for Ip20/Is48; TASK-022 `TASK-023B-FAST-STAGED-UPDATE/head_inputs/{case}` for other three; renderer [`a105ccc36`](https://github.com/zheng1524/ring-first-3d/commit/a105ccc36d05dff40ae41cffe93645027b63f474) | `registration/SELECTED.json`, `AB_SURFACE.npz`, `AB_CAMERAS.npz`, `FRAMES.json`, original A/B RGB/Mask, native A depth, **target-video** `RING_*.npz` → five [A→B figures](#five-real-ab-pairs) and [frozen metrics](results/A_TO_B_FROZEN_RESULTS.json). | A triangles and A/B c2w already in one COMMON mm frame. Original `reprojection.render()` receives `identity` as its final transform. Pixels from B Mask are used for display clipping and evaluation only. |
| Full trusted HERO height | `TASK-024-REGISTERED-HERO-HEIGHT/reproduce.sh`, [`82d7ca7e6`](https://github.com/zheng1524/ring-first-3d/commit/82d7ca7e6642419a7c6bb81c15f1d0b68ac0bde4); `code/run.py`, `code/select_height.py` | All 1,153 M4/003 trusted source instances → 65 configurations, [configuration CSV](results/CONFIGURATION_HEIGHT_COMPARISON.csv), [39-group CSV](results/GROUP_HEIGHT_COMPARISON.csv). **This is not the five selected A/B pair pool.** | Registered/corrected trusted vertices in COMMON mm; normalized frozen base normal. After the frozen sparse-island filter, `H = max(n·V) − min(n·V)` includes points on both sides of base. Group uses maximum available configuration height without GT selection. |
| Historical full body / stalk | `TASK-023B-FAST-STAGED-UPDATE/start.sh`, [`e9aa6d180`](https://github.com/zheng1524/ring-first-3d/commit/e9aa6d18020447e1febfe37b7162b5905b1594b5) | M4 → BODY-INIT-002 → **BASE-FIRST-003 correction** → HERO018/020/021/022/023A head/solid route → 16-case [history CSV](results/HISTORICAL_BODY_16.csv). This is an appendix, not the visible-surface mainline. | Metric reconstruction mm. GT solid IoU uses evaluation-only rigid Oracle placement; deployment pose remains unknown. |

The local route registry describes other routes but has no single already registered composed route for these frozen outputs. This directory records their verified composition without editing either repository's established route registry. [Technical audit](TECHNICAL_REPORT.md) covers source identity, arithmetic and limitations.

## Gallery and results

### Five real A→B pairs

Each panel preserves real A texture, real B view, target-visible **black Ring CAD**, gray unsupported areas, common/uncovered/outside pixels and 5 mm scale at median predicted depth. The target B Mask clips background **only for display** inside the B polyp. `evaluate()` separately uses the B Mask as the coverage denominator and common-support selector; it never changes A polyp prediction or RGB. Known CAD first-hit visibility is modeled; unknown B-tissue occlusion is not.

| Pair | A → B raw frame | Common / B Mask | Coverage | Figure |
| --- | --- | ---: | ---: | --- |
| Ip20_R10_005 | 005/94 → 005/703 | 20,631 / 24,305 | 84.88% | [real six-panel](figures/a_to_b/Ip20_R10_005.png) · [3D spatial relation](figures/spatial/Ip20_R10_005.png) |
| IIa14_R5 | 005/571 → 005/1071 | 12,628 / 14,975 | 84.33% | [real six-panel](figures/a_to_b/IIa14_R5.png) |
| Is48_R5 | 005/507 → **004/378** | 3,954 / 4,358 | 90.73% | [real six-panel](figures/a_to_b/Is48_R5.png) · [3D spatial relation](figures/spatial/Is48_R5.png) |
| Ip62_R5 | 004/156 → 004/1173 | 5,879 / 8,474 | 69.38% | [real six-panel](figures/a_to_b/Ip62_R5.png) |
| Ip56_R10_004 | 004/0 → 004/664 | 2,866 / 4,458 | 64.29% | [real six-panel](figures/a_to_b/Ip56_R10_004.png) |

The two spatial diagrams draw the actual frozen A surface, A/B camera centers and **B-video Ring CAD** in COMMON mm. They are display geometry, not another accuracy measure. Ip20 A/B HERO share three parent frames. All five are conditional projections; independent target 3D distance is `NaN / NOT_EVALUABLE_NO_INDEPENDENT_TARGET_DEPTH`.

### Full-cloud height

[39-group comparison](figures/height/GROUP_HEIGHT_COMPARISON.png) · [agreement plot](figures/height/HEIGHT_AGREEMENT.png) · [Ip20 retained span](figures/height/Ip20_R10_005_HERO_SPAN.png) · [Is48 retained span](figures/height/Is48_R5_HERO_SPAN.png) · [all groups CSV](results/GROUP_HEIGHT_COMPARISON.csv) · [all configurations CSV](results/CONFIGURATION_HEIGHT_COMPARISON.csv).

Independent CSV arithmetic in [AUDIT_RECALCULATED.json](results/AUDIT_RECALCULATED.json) gives **39 acquisition groups, 35 evaluable, group MAE 0.9134115 mm, median absolute error 0.7312557 mm**. Four groups remain `NOT_EVALUABLE_NO_HERO`. The R1 terminal receipt gives **79 videos, 62 with output, 1,153 trusted HERO sources**. These are acquisition/source counts, not 39 proven independent physical specimens. GT height is original Blender evaluated-world Z span in mm; it is read only for comparison, never for prediction selection.

## Reproduce from this directory

Use [paths.example.json](config/paths.example.json) as the single machine-path map. Copy it outside Git and set `HERO_SCENE_PATHS=/absolute/paths.json` when paths differ. Current workstation environment used Python 3.12.13 with NumPy 2.4.6, OpenCV 4.11.0, Open3D 0.19.0, Trimesh 5.1.1, Pillow 12.3.0 and Matplotlib 3.10.8. This is an environment observation, not a bundled environment. [Asset manifest](ASSETS.md) pins source commits and hashes; frozen source-file SHA-256 values are in the five-pair results JSON.

From the DXY repository root, with all frozen local caches present:

```bash
python3 research/hero_scene/code/audit_tables.py
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/hero_scene_mpl \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
/home/liu/polyp_research/ring_anchor_3d/.venv/bin/python \
research/hero_scene/code/render_frozen_pairs.py --cases Ip20_R10_005 Is48_R5
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/hero_scene_mpl \
/home/liu/polyp_research/ring_anchor_3d/.venv/bin/python \
research/hero_scene/code/show_spatial_relation.py
```

The adapter checks frozen selection, source pool, frame/camera consistency, original PLY RGB, native depth, CAD and applicable TASK-021 freeze SHA before rendering. It writes `results/LOCAL_REPLAY.json` and `figures/replay/`. Replayed figures for the two named cases were **byte-identical** to the frozen PNGs. Recomputed coverage and self-check dictionaries were identical; source hash **values** were identical although absolute path keys changed to this source checkout. `audit_tables.py` checks `height = retained_max − retained_min` for every evaluable configuration, group maximum choice, error against GT, all four unavailable groups and five coverage fractions. It uses CSV/JSON only and does not run inference.

When caches are missing, restore the original route in order, using its pinned commits and the original local raw data/model assets: R1 `python -m ring_first_3d.v6_raw.full_run run --config <R1 FULL_RUN.json>`; M4 `bash experiments/TASK-V6-R1-M4-REGISTRATION-MAINLINE-002/run.sh --resume`; BASE-FIRST-003 `bash run_python.sh code/batch003.py --workers 2` from its task directory; TASK-021 `bash experiments/TASK-021-MULTI-HERO-HEAD-REFINEMENT/reproduce021.sh /absolute/new/task021/run` for its frozen A/B pairs. The TASK-022 `head_inputs` come from the historical TASK-023B route; its `start.sh` also runs body fitting and GT evaluation, so restoring those three pair caches is an explicit historical dependency, not part of height computation. For full height restoration use the original TASK-024 `reproduce.sh` after 003/023B catalogue and GT export assets exist. See [ASSETS.md](ASSETS.md) for exact external identity. The present audit **did not** rerun R1, M4, BASE-FIRST, the 023B fit, full height replay or depth inference.

## Appendix: historical body and stalk exploration

[The idea figure](figures/history/BODY_FIT_IDEA.png) shows a full solid aligned to GT for comparison, and [the Is48 counterexample](figures/history/BODY_FIT_COUNTEREXAMPLE.png) shows the failure boundary. [All 16 rows](results/HISTORICAL_BODY_16.csv) retain fitted-head/solid status, FIT/HOLDOUT metrics and Oracle GT overlap. Is48 has 3D solid IoU **0.3343** after evaluation-only rigid alignment, despite its A→B 2D coverage of **90.73%**; its historical fitted height was 0.671 mm versus GT 1.800 mm. New stalk candidates were mostly rejected or retained as diagnostics. The 023B body route **actually consumed BASE-FIRST-003 corrected sources** and later head/arc refinements; do not describe it as a direct uncorrected M4 fit. Its GT alignment is an Oracle aid, never an end-to-end deployment result.
