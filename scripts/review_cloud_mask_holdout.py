#!/usr/bin/env python3
"""Keep the original cloud footprint in each Landsat holdout comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import METHODS, PROFILE, read_fields, save_image, sha
from scripts.export_ndvi_timeseries import write_csv
from scripts.run_acquisition_holdout import FULL_GRID
from scripts.run_annual_acquisition_holdout import MODERATE_OUTPUT

PREDICTORS = {name: METHODS[name] for name in ("temporal", "ridge", "boosting")}
DEFAULT_OUTPUT = MODERATE_OUTPUT.with_name("clayton_2005_2026_original_cloud_mask")
SUPPORT = {
    0: ("Other original NoData", "#e2e7eb"),
    1: ("Paired clear pixel", "#78a9b0"),
    2: ("Original cloud", "#f2b452"),
    3: ("Original shadow", "#906ab9"),
    4: ("Observed, missing a prediction", "#c9444e"),
}


def read_band(path):
    with rasterio.open(path) as source:
        grid = (source.height, source.width, source.transform, source.crs)
        expected = tuple(PROFILE[key] for key in ("height", "width", "transform", "crs"))
        if grid != expected or source.count != 1:
            raise ValueError(f"Unexpected Landsat grid or band count in {path}")
        return source.read(1, masked=True).filled(np.nan)


def paired_support(observed, predictions, qa):
    """Preserve original NoData and show why otherwise clear pixels were excluded."""
    if not np.isin(qa, [0, 1, 2]).all():
        raise ValueError("Cloud footprint must use 0 other, 1 cloud and 2 shadow")
    qa_clear = qa == 0
    visible = qa_clear & np.isfinite(observed)
    common = visible & np.logical_and.reduce([np.isfinite(image) for image in predictions.values()])
    status = np.zeros(qa.shape, dtype=np.uint8)
    status[visible] = 4
    status[common] = 1
    status[qa == 1] = 2
    status[qa == 2] = 3
    return common, status


def score(observed, reconstructed, mask):
    error = reconstructed[mask].astype(np.float64) - observed[mask]
    count = len(error)
    sse = float(np.dot(error, error))
    return {"matched_pixels": count, "squared_error_sum": sse,
            "rmse": float(np.sqrt(sse / count)) if count else None}


def draw_date(path, case, observed, masked, status, fields, scores, *, methods=PREDICTORS):
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, len(methods) + 2, figsize=(3 * (len(methods) + 2), 4.25), layout="constrained")
    day = case["date"]
    fig.suptitle(f"Clayton | Withheld Landsat {day} | {case['cloud_shadow_fraction']:.1%} original cloud and shadow",
                 fontsize=15, fontweight="bold")
    colors = plt.get_cmap("viridis").with_extremes(bad="#e2e7eb")
    for ax, (title, image) in zip(axes[:-1], [
        ("Original QA-clear Landsat", observed),
        *[(f"{methods[key].replace('Nonlinear neighborhood', 'Neighborhood')}\n"
           + (f"NDVI RMSE {scores[key]:.4f}" if scores[key] is not None else "No matched pixels"), masked[key])
          for key in methods],
    ]):
        rendered = ax.imshow(image, cmap=colors, vmin=-.2, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
    axes[-1].imshow(status, cmap=ListedColormap([color for _, color in SUPPORT.values()]),
                   vmin=-.5, vmax=4.5, interpolation="nearest")
    axes[-1].set_title("Original cloud and comparison mask", fontsize=10)
    for ax in axes:
        ax.contour(fields, levels=[.5], colors="#fff9a4", linewidths=.55)
        ax.set_axis_off()
    axes[-1].legend(handles=[Patch(color=color, label=label) for label, color in SUPPORT.values()],
                   bbox_to_anchor=(.5, 0), loc="upper center", frameon=False, fontsize=7)
    fig.colorbar(rendered, ax=axes[:-1], orientation="horizontal", shrink=.75, label="NDVI")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def run(baseline, output):
    manifest = baseline / "run.json"
    report = json.loads(manifest.read_text(encoding="utf-8"))
    if "cloud_cover_band" not in report:
        raise ValueError("Use the whole-acquisition holdout with original Landsat QA footprints")
    fields = baseline / "fields.gpkg"
    _, field_masks = read_fields(fields)
    field_union = np.logical_or.reduce(tuple(field_masks.values()))
    shutil.copy2(fields, output / fields.name)
    score_rows, field_rows, coverage_rows = [], [], []
    for case in report["cases"]:
        day = case["date"]
        source, target = baseline / "dates" / day, output / "dates" / day
        target.mkdir(parents=True)
        observed = read_band(source / "truth_NDVI.tif")
        qa = read_band(source / "withheld_cloud_shadow.tif")
        predictions = {key: read_band(source / f"{key}_NDVI.tif") for key in PREDICTORS}
        if np.any((qa != 0) & np.isfinite(observed)):
            raise ValueError(f"Original NDVI includes pixels marked as withheld cloud or shadow on {day}")
        common, status = paired_support(observed, predictions, qa)
        field_score_mask = common & field_union
        np.testing.assert_array_equal(field_score_mask, read_band(source / "score_mask.tif") == 1,
                                      err_msg=f"Previously matched score support changed on {day}")
        shutil.copy2(source / "truth_NDVI.tif", target / "original_NDVI.tif")
        shutil.copy2(source / "withheld_cloud_shadow.tif", target / "withheld_cloud_shadow.tif")
        shutil.copy2(source / "score_mask.tif", target / "score_mask.tif")
        save_image(target / "comparison_support.tif", status, FULL_GRID,
                   ["Original Landsat visibility and paired prediction support"])
        masked = {key: np.where(common, image, np.nan) for key, image in
                  {"paired_original": observed, **predictions}.items()}
        for key, image in masked.items():
            save_image(target / f"{key}_NDVI.tif", image, FULL_GRID, ["NDVI on paired clear pixels"],
                       date=day, cloud_mask="Original Landsat QA cloud and shadow retained as NoData")

        scope = {"date": day, "cloud_class": case["cloud_class"],
                 "cloud_shadow_fraction": case["cloud_shadow_fraction"]}
        daily_scores = {}
        for method in PREDICTORS:
            stats = score(observed, masked[method], field_score_mask)
            daily_scores[method] = stats["rmse"]
            score_rows.append({**scope, "method": method, **stats})
            for fid, field in field_masks.items():
                field_rows.append({**scope, "field_id": fid, "method": method,
                                   **score(observed, masked[method], common & field)})
        for name, area in (("Clayton chip", np.ones_like(common)), ("Three study fields", field_union)):
            coverage_rows.append({**scope, "area": name, "total_pixels": int(area.sum()),
                                  **{f"status_{key}_pixels": int(np.count_nonzero(area & (status == key)))
                                     for key in SUPPORT}})
        draw_date(target / "comparison.png", case, observed, masked, status, field_union, daily_scores)
    groups = {
        "all dates": score_rows,
        "moderate": [row for row in score_rows if row["cloud_class"] == "moderate"],
        "outside moderate range": [row for row in score_rows if row["cloud_class"] != "moderate"],
    }
    pooled = []
    for group_name, rows in groups.items():
        for method in PREDICTORS:
            group = [row for row in rows if row["method"] == method]
            count = sum(row["matched_pixels"] for row in group)
            sse = sum(row["squared_error_sum"] for row in group)
            pooled.append({"scope": group_name, "method": method, "matched_pixel_dates": count,
                           "rmse": float(np.sqrt(sse / count)) if count else None})
    write_csv(output / "rmse_pooled.csv", pooled)
    write_csv(output / "rmse_by_date.csv", score_rows)
    write_csv(output / "rmse_by_field_and_date.csv", field_rows)
    write_csv(output / "mask_coverage.csv", coverage_rows)
    result = {
        "comparison_type": "original Landsat cloud footprint",
        "source_run_sha256": sha(manifest),
        "grid": report["grid"],
        "test_years": report["test_years"],
        "cloud_cover_band": report["cloud_cover_band"],
        "cases": [{"date": c["date"], "cloud_class": c["cloud_class"], "cloud_shadow_fraction": c["cloud_shadow_fraction"]}
                  for c in report["cases"]],
        "methods": PREDICTORS,
        "support_classes": SUPPORT,
        "pooled_rmse": pooled,
    }
    (output / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Exported {len(report['cases'])} masked Landsat comparisons", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=MODERATE_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".cloud_mask_review_") as folder:
        work = Path(folder) / args.output.name
        work.mkdir()
        run(args.baseline, work)
        work.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
