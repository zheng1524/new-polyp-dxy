"""Independent arithmetic audit of published frozen scene and height tables."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "results" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    return float(row[key]) if row[key] else None


def main():
    groups = rows("GROUP_HEIGHT_COMPARISON.csv")
    configurations = rows("CONFIGURATION_HEIGHT_COMPARISON.csv")
    by_group = defaultdict(list)
    for row in configurations:
        by_group[row["group"]].append(row)
        if number(row, "height_mm") is not None:
            assert math.isclose(number(row, "height_mm"),
                                number(row, "retained_max_height_mm") - number(row, "retained_min_height_mm"),
                                abs_tol=1e-9)
    assert len(groups) == 39 and len(configurations) == 65
    errors = []
    unavailable = []
    for row in groups:
        candidates = [r for r in by_group[row["group"]] if number(r, "height_mm") is not None]
        height = number(row, "height_mm")
        if not candidates:
            assert height is None and row["status"] == "NOT_EVALUABLE_NO_HERO"
            unavailable.append(row["group"])
            continue
        selected = max(candidates, key=lambda r: number(r, "height_mm"))
        assert row["configuration"] == selected["configuration"]
        assert math.isclose(height, number(selected, "height_mm"), abs_tol=1e-9)
        assert math.isclose(height, number(row, "retained_max_height_mm") - number(row, "retained_min_height_mm"), abs_tol=1e-9)
        error = height - number(row, "GT_height_mm")
        assert math.isclose(error, number(row, "error_mm"), abs_tol=1e-9)
        errors.append(error)
    assert len(errors) == 35 and len(unavailable) == 4
    absolute = [abs(x) for x in errors]
    scene = json.loads((ROOT / "results/A_TO_B_FROZEN_RESULTS.json").read_text())
    coverage = {}
    for row in scene:
        metrics = row["A_to_B"]
        common = metrics["common_pixels"]
        target = metrics["target_Polyp_pixels"]
        predicted = metrics["prediction_valid_pixels"]
        assert common + metrics["uncovered_target_pixels"] == target
        assert common + metrics["predicted_outside_target_pixels"] == predicted
        ratio = common / target
        assert math.isclose(ratio, metrics["target_coverage"], abs_tol=1e-12)
        coverage[row["case"]] = dict(common_pixels=common, target_mask_pixels=target,
                                     coverage=ratio, target_video=row["B_video"],
                                     transform=row["transform"])
    terminal = json.loads((ROOT / "provenance/UPSTREAM_TERMINAL.json").read_text())["progress"]
    assert (terminal["groups_total"], terminal["videos_total"], terminal["videos_with_output"],
            terminal["trusted_nonempty"]) == (39, 79, 62, 1153)
    report = dict(group_N=len(groups), configuration_N=len(configurations), evaluable_group_N=len(errors),
                  unavailable_groups=unavailable, group_MAE_mm=statistics.mean(absolute),
                  group_median_absolute_error_mm=statistics.median(absolute),
                  video_N=terminal["videos_total"], video_with_output_N=terminal["videos_with_output"],
                  trusted_HERO_source_N=terminal["trusted_nonempty"], A_to_B=coverage)
    (ROOT / "results/AUDIT_RECALCULATED.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
