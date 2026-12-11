#!/usr/bin/env python3
"""Compare full-chip NDVI reconstructions on three annual Landsat holdouts."""
from __future__ import annotations

import argparse
from collections import Counter
from csv import DictWriter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from joblib import dump
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import Restorer, read_fields, save_image
from scripts.collect_ndvi_inputs import GRID, SPRING_FALL_CACHE
from scripts.evaluate_landsat_blend import METHODS as BLEND_INPUTS, calibrate, forward_development
from scripts.export_ndvi_timeseries import write_csv
from scripts.review_cloud_mask_holdout import score
from scripts.run_acquisition_holdout import FULL_GRID, collect_training, read_landsat
from scripts.run_annual_acquisition_holdout import MODERATE_OUTPUT, YEARS, select_year
from scripts.tune_blank_boosting import fingerprint
from stair.ndvi import ndvi
from stair.nonlinear_spatial import fit_model

DEFAULT_OUTPUT = MODERATE_OUTPUT.with_name("clayton_2005_2026_clear_chip_holdout")
METHODS = {"temporal": "Temporal interpolation", "ridge": "Linear ridge",
           "boosting": "Neighborhood boosting", "blend": "Calibrated NDVI blend"}
SUPPORT = {0: ("Missing Landsat reference", "#e2e7eb"),
           1: ("Scored on identical pixels", "#538e96"),
           2: ("Observed Landsat, missing model estimate", "#c9444e")}
SCORE_TOLERANCE = 1e-7


def choose(cache):
    height, width = GRID["dimensions"][1], GRID["dimensions"][0]
    chip = np.ones((height, width), dtype=bool)
    for year in YEARS:
        landsat = read_landsat(cache, year)
        selected, audit = select_year(landsat, year, {"chip": chip}, set(), exact_three=True,
                                      prefer_complete_chip=True)
        audit = {"year": year, "fully_observed_candidates": audit["complete_field_truth_candidates"],
                 "selected_dates": [case["date"] for case in selected],
                 "selected_complete_references": sum(not case["partial_truth"] for case in selected)}
        print(f"{year}: {audit['selected_complete_references']} of 3 references cover the whole chip", flush=True)
        yield year, selected, audit


def winner(values):
    ranked = sorted((value, name) for name, value in values.items() if value is not None)
    if len(ranked) < 2:
        return "unscored", None
    gap = ranked[1][0] - ranked[0][0]
    return (ranked[0][1], gap) if gap > SCORE_TOLERANCE else ("tie", gap)


def draw_comparison(path, day, observed, results, scores, fields, coverage):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(15, 4.5))
    fig.subplots_adjust(left=.018, right=.982, top=.76, bottom=.21, wspace=.075)
    fig.suptitle(f"Clayton | Entire Landsat acquisition withheld | {day}", y=.97, fontsize=16, fontweight="bold")
    fig.text(.5, .879, f"{coverage['observed_pixels']:,} observed chip pixels   ·   "
                       f"{coverage['matched_pixels']:,} matched pixels scored   ·   30 m NDVI",
             ha="center", fontsize=10)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#e2e7eb")
    for ax, (name, values) in zip(axes, {"original": observed, **results}.items()):
        if name == "original":
            title = "Observed Landsat\n" + ("Fully observed chip" if coverage["full_reference"] else "Partial observed chip")
        else:
            title = METHODS[name] + (f"\nRMSE {scores[name]:.5f}" if scores[name] is not None else "\nNo matched score")
        ax.set_title(title, fontsize=10)
        rendered = ax.imshow(values, cmap=cmap, vmin=-.2, vmax=1, interpolation="nearest")
        ax.contour(fields, levels=[.5], colors="#fff9a4", linewidths=.55)
        ax.set_axis_off()
    scale = fig.add_axes([.24, .137, .52, .032])
    fig.colorbar(rendered, cax=scale, orientation="horizontal", label="NDVI")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(cache, selections, held_out, ridge, boosting, weights, fields, output):
    dates, field_rows, cases = [], [], []
    field_union = np.logical_or.reduce(tuple(fields.values()))
    for year, selected, _ in selections:
        landsat = read_landsat(cache, year)
        permitted = {day: values for day, values in landsat.items() if day not in held_out}
        restorer = Restorer(permitted, ridge, boosting)
        for case in selected:
            day = case["date"]
            restored, _, audit = restorer.run(day, np.full_like(landsat[day], np.nan))
            if held_out.intersection(audit["temporal_dates"]) or audit["reference_date"] in held_out:
                raise RuntimeError(f"Withheld Landsat leaked into reconstruction of {day}")
            if audit["reference_date"] != case["expected_reference_date"]:
                raise RuntimeError(f"Reference selection changed on {day}")
            observed = ndvi(landsat[day])[0]
            results = {name: ndvi(restored[name])[0] for name in BLEND_INPUTS}
            comparison = np.logical_and.reduce([np.isfinite(p) for p in results.values()])
            results["blend"] = sum(weights[name] * values for name, values in results.items())
            observed_valid = np.isfinite(observed)
            common = observed_valid & comparison
            folder = output / "dates" / day
            status = np.where(common, 1, 2 * observed_valid)
            rasters = {"original_NDVI": observed, "paired_original_NDVI": np.where(common, observed, np.nan),
                       "comparison_support": status, "score_mask": common,
                       **{f"{name}_NDVI": values for name, values in results.items()}}
            for name, values in rasters.items():
                save_image(folder / f"{name}.tif", values, FULL_GRID, [name], date=day)
            row = {"date": day, "full_reference": bool(observed_valid.all()),
                   "full_reconstruction": bool(comparison.all()), "chip_pixels": observed.size,
                   "observed_pixels": int(observed_valid.sum()), "matched_pixels": int(common.sum())}
            scores = {name: score(observed, values, common)["rmse"] for name, values in results.items()}
            best, margin = winner(scores)
            row.update({f"{name}_rmse": value for name, value in scores.items()},
                       best_method=best, margin_to_next=margin)
            dates.append(row)
            cases.append({**row, **audit})
            for field_id, mask in fields.items():
                shared = common & mask
                field_scores = {name: score(observed, values, shared)["rmse"] for name, values in results.items()}
                field_rows.append({"date": day, "field_id": field_id, "matched_pixels": int(shared.sum()),
                                   **{f"{name}_rmse": value for name, value in field_scores.items()}})
            draw_comparison(folder / "comparison.png", day, observed, results, scores, field_union, row)
    write_csv(output / "rmse_by_date.csv", dates)
    write_csv(output / "rmse_by_field_and_date.csv", field_rows)
    # Retain a useful CSV header even if a future archive has no strict wins.
    selected = sorted((row for row in dates if row["best_method"] == "boosting"),
                      key=lambda row: (-row["margin_to_next"], row["date"]))
    for name, rows in (("boosting_wins.csv", selected), ("boosting_complete_chip_wins.csv", [
        row for row in selected if row["full_reference"] and row["full_reconstruction"]
    ])):
        with (output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = DictWriter(stream, fieldnames=list(dates[0]))
            writer.writeheader()
            writer.writerows(rows)
    return cases


def run(cache, fields_path, output, workers):
    selections = list(choose(cache))
    held_out = {case["date"] for _, selected, _ in selections for case in selected}
    if len(held_out) != 3 * len(YEARS):
        raise RuntimeError("Expected exactly three distinct target acquisitions each year")
    geometries, fields = read_fields(fields_path)
    geometries.to_file(output / "fields.gpkg", layer="fields")
    ridge, features, residuals, weights, history = collect_training(cache, held_out, years=YEARS, blank_target=True)
    if any(held_out.intersection(block["available_dates"]) for block in history.values()):
        raise RuntimeError("A withheld Landsat date entered model training")
    boosting = fit_model("spatial_boosting", features, residuals, weights, workers)
    ridge.save(output / "ridge.npz")
    dump(boosting, output / "boosting.joblib", compress=3)
    folds, development = forward_development(cache, held_out, fields, features, residuals, weights, history, workers)
    chosen, candidates = calibrate(folds)
    blend_weights = candidates[chosen]["weights"]
    calibration = {"selected": chosen, "candidates": candidates, "development_folds": development}
    (output / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    print(f"Locked blend weights: {blend_weights}", flush=True)
    cases = evaluate(cache, selections, held_out, ridge, boosting, blend_weights, fields, output)
    complete = [c for c in cases if c["full_reference"] and c["full_reconstruction"]]
    summary = {"fully_observed_dates": sum(c["full_reference"] for c in cases), "complete_chip_dates": len(complete),
               "best_model_on_complete_chips": dict(Counter(c["best_method"] for c in complete)),
               "best_model_all_dates": dict(Counter(c["best_method"] for c in cases))}
    report = {
        "comparison_type": "clear chip annual holdout", "cases": cases, "methods": METHODS,
        "support_classes": SUPPORT, "test_years": list(YEARS), "test_dates": sorted(held_out),
        "training_dates": ridge.training_dates, "training_pixel_dates": ridge.training_pixel_dates,
        "training_audit": history, "annual_selection": [audit for _, _, audit in selections],
        "training_cache_sha256": {str(year): fingerprint(cache / f"clayton_{year}.npz") for year in YEARS},
        "blend_weights": blend_weights, "summary": summary,
        "selection": "Choose three dates per year before fitting. Require two-sided support on some observed pixels "
                     "for all three dates whenever feasible. Then prioritize the number of fully observed chips, "
                     "the number of observed pixels, and complete prediction support.",
        "scoring": "Use common finite original and reconstructed NDVI across the entire 30 m chip. "
                   "Three field-level comparison scores are also exported.",
    }
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--fields", type=Path, default=SPRING_FALL_CACHE.parent / "field_boundaries_2025/candidate_fields.gpkg")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a fresh destination and positive worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".clear_chip_") as temp:
        work = Path(temp) / args.output.name
        work.mkdir()
        with threadpool_limits(limits=args.workers):
            run(args.cache, args.fields, work, args.workers)
        work.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
