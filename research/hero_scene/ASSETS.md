# Source and asset lock

## Code identities

| Dependency | Pinned commit / hash | Used here |
| --- | --- | --- |
| R1 actual execution | `29874fe61f59c429fb83d2377ab707c847992ef8`; executed run config SHA-256 `c16895ee69d0a965f5f1e18b88fa42e714dd47231721f103438e32b07a93bb54`; R1 manifest SHA-256 `d414c797d66cdce88f5edf6793b10709cd74cfa0fe9e15a6dd2b977df2770515` | 79-video raw → camera/HERO run; [terminal receipt](provenance/UPSTREAM_TERMINAL.json) |
| M4-002 | `80d00ad3530abfd782e27a2c1981a272bf9739e`; original M4 solver `efa0adfb` pinned by its `code/pinned.py` | video common coordinates and trusted faces |
| BASE-FIRST-003 | `01561e9144447205ae9598b61733146006326ed6` | corrected sources and frozen base normal for height and later head/body route |
| A/B renderer | `a105ccc36d05dff40ae41cffe93645027b63f474`; original renderer SHA-256 `1214f3e99315521270946f1136eb7b9ebb67f9f35d4a1c4d0f2894ecef4f29a8`; unchanged reprojection kernel SHA-256 `0171f5a56d08ccce6c57cac8e04839c3ca9df5c3a4be9f1053a6920181d022d1`; cleaning protocol SHA-256 `99c00fe52effa2589c21ad93c2f06a3b1c4d9c86c4c0c37b9bf5a2db33495b56` | [adapted renderer](code/render_frozen_pairs.py) retains render/evaluate and geometry/visibility logic; only path map, case selection and output location added |
| TASK-021 frozen A/B cache | source worktree HEAD `b1bd5e8958f74cfb7227988b6b9823a5affee008` plus per-asset SHA-256 in [frozen results](results/A_TO_B_FROZEN_RESULTS.json) | Ip20 and Is48 |
| TASK-022 / TASK-024 | `82d7ca7e6642419a7c6bb81c15f1d0b68ac0bde4` | other three A/B cache snapshots and latest full-span height |
| Historical 023B | `e9aa6d18020447e1febfe37b7162b5905b1594b5` | 16-case body/stalk appendix; no geometry copied |

`height_selection.py` is copied unchanged from TASK-024 `code/height.py`; it contains its frozen sparse-island selection function. The complete configuration replay remains in pinned TASK-024 `code/run.py` + `code/select_height.py` and depends on the original M4/003 artifacts. [audit_tables.py](code/audit_tables.py) independently checks published small tables; it is not a substitute for replaying the full point cloud.

## External assets kept local

The published bundle contains selected PNGs, compact CSV/JSON and code only. It does **not** include original videos, segmentation cache, model checkpoints, dense native depth, all trusted PLY/NPZ meshes, the 023B candidate pool, GT Blender files or a Python environment. Original paths vary by workstation; edit only [the path map](config/paths.example.json), preferably in an untracked copy selected through `HERO_SCENE_PATHS`. The R1 HERO official source is pinned to upstream commit `5bd49bba0992aa56060e1aa3bb40b2150b04726f` with per-file hashes in `src/ring_first_3d/mainline/native/upstream_source_lock.json` at R1 execution commit (lock SHA-256 `83a81ec6f4e5826a1e4f9ab7671a647e569744f8b800105d961442ce422be50e`). The required external HERO checkpoint SHA-256 is `00878bab903b1d384cd6bb9ea092e247a9036d429cb8bcc3d6dcbb81f67e556d`, as enforced by `native/hero.py`. No substitute checkpoint is implied here.

For the five A/B cases, the [frozen results JSON](results/A_TO_B_FROZEN_RESULTS.json) records the SHA-256 of every `SELECTED.json`, pool source, AB surface/camera package, frame RGB/Mask, original PLY, native depth, target Ring CAD and cleaning/kernel dependency. In TASK-021, `SURFACE_FREEZE.json` additionally locks its files. The two replayed cases verified every listed input digest; all **digest values** match frozen results. Absolute path keys differ for the two code/protocol files because this audit uses the source checkout rather than the old temporary worktree.

| Case | Selected pair SHA-256 | AB surface SHA-256 | AB camera SHA-256 | **B Ring CAD SHA-256** |
| --- | --- | --- | --- | --- |
| Ip20_R10_005 | `8735bf1844b845f193171be7e8895b51de502393f575233fb7fc180bbc066137` | `32687057b476945a498a239b0374093c1441f8e5110614a205363b73d350c0a4` | `40389fb718290d6b3d31ecbb111eb952f39edb75d76c5812b30a091f6e04c13e` | `RING_005.npz`: `56bac8793f1815aefefd6ea64f2aee36ef9315906d5217d40345d5880a46910f` |
| Is48_R5 | `0a1be508f89ca75757d01c6b1226b8276a2eb1f85e7cf7520eac79ed2be77f2f` | `dc5fcfc4cb41f6b05ae68307c840203b0b9243fc607435b24d8ae7e412f4c0cb` | `a65f068030cb95191f047ec369ae15a958364b4d4d0875bcf3a534277d815c4a` | `RING_004.npz`: `dee04ef59ba30a7c441e922a0d8de26645a7af2250885c2f44b17faf3fb901f6` |

The TASK-024 [prediction freeze](provenance/PREDICTION_FREEZE.json), [selection freeze](provenance/HEIGHT_SELECTION_FREEZE.json) and [policy](provenance/HEIGHT_POLICY.json) preserve 65-configuration identity and the two-sided span rule. Their path fields refer to the original workstation cache; on a different machine, map the task root and verify each SHA before reusing any cached mesh or measurement. Existence alone is insufficient. For a cold restoration, first recover the pinned R1 data/model inputs, then M4, BASE-FIRST-003, the 023B catalogue and the original Blender GT exports as described in the [README](README.md). Those stages are scientifically expensive and were not rerun in this migration.
