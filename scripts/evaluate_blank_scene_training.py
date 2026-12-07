#!/usr/bin/env python3
"""Test training on blank acquisitions using the frozen cloudy Landsat holdout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from joblib import dump
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import Restorer, read_fields
from scripts.collect_ndvi_inputs import SPRING_FALL_CACHE
from scripts.compare_cloudy_holdout_methods import OUTPUT as COMPARISON
from scripts.export_annual_holdout_sheets import read_band
from scripts.export_ndvi_timeseries import write_csv
from scripts.run_acquisition_holdout import read_landsat, train
from scripts.run_cloudy_acquisition_density import DEFAULT_OUTPUT as CLOUDY, ERROR_BANDWIDTH, NDVI_BANDWIDTH
from stair.holdout_density import gaussian_density
from stair.ndvi import ndvi

OUTPUT = CLOUDY.parent / "clayton_blank_scene_training_check"
METHODS = {
    "temporal": "Temporal interpolation",
    "ridge_partial": "Ridge trained on partial gaps",
    "boosting_partial": "Boosting trained on partial gaps",
    "ridge_blank": "Ridge trained on blank scenes",
    "boosting_blank": "Boosting trained on blank scenes",
}


def measure(values, truth):
    error = values - truth
    if not error.size:
        return {"estimate_mean": None, "estimate_sd": None, "bias": None, "error_sd": None,
                "rmse": None, "mae": None, "wasserstein": None,
                "squared_error_sum": 0., "signed_error_sum": 0., "absolute_error_sum": 0.}
    return {"estimate_mean": float(values.mean()), "estimate_sd": float(values.std()),
            "bias": float(error.mean()), "error_sd": float(error.std()), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error))),
            "wasserstein": float(np.mean(np.abs(np.sort(values) - np.sort(truth)))),
            "squared_error_sum": float(np.square(error).sum()), "signed_error_sum": float(error.sum()),
            "absolute_error_sum": float(np.abs(error).sum())}


def pooled(rows):
    n = sum(row["scored_pixels"] for row in rows)
    return {"scored_pixel_dates": n, "field_dates": sum(row["scored_pixels"] > 0 for row in rows),
            "rmse": float(np.sqrt(sum(r["squared_error_sum"] for r in rows) / n)),
            "bias": sum(r["signed_error_sum"] for r in rows) / n,
            "mae": sum(r["absolute_error_sum"] for r in rows) / n,
            "mean_rmse_across_field_dates": float(np.mean([r["rmse"] for r in rows if r["rmse"] is not None]))}


def draw_examples(path, examples):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    display = ("original", "boosting_partial", "boosting_blank")
    titles = ("Withheld Landsat", "Boosting trained on partial gaps", "Boosting trained on blank scenes")
    colors = ("#172435", "#cf4a22", "#007e73")
    styles = ("-", "--", "-.")
    samples = [data for _, _, data in examples]
    low = min(data[name].min() for data in samples for name in display) - .16
    high = max(data[name].max() for data in samples for name in display) + .16
    limit = max(np.abs(data[name] - data["original"]).max() for data in samples for name in display[1:]) + .1
    axis_ndvi = np.linspace(low, high, 601)
    axis_error = np.linspace(-limit, limit, 601)
    fig, axes = plt.subplots(len(examples), 2, figsize=(12.7, 8.6), squeeze=False)
    fig.subplots_adjust(left=.085, right=.97, bottom=.11, top=.79, wspace=.23, hspace=.82)
    fig.text(.085, .958, "Does blank-scene training reduce NDVI error?", fontsize=21, va="top",
             color=colors[0], weight="bold")
    fig.text(.085, .902, "Same Landsat holdouts and scored pixels | Three previously discussed examples",
             fontsize=11, color="#455267")
    fig.legend(handles=[Line2D([0], [0], color=c, ls=s, lw=1.8, label=t) for c, s, t in zip(colors, styles, titles)],
               loc="upper left", bbox_to_anchor=(.077, .883), ncols=3, frameon=False)
    for index, (fid, day, data) in enumerate(examples):
        left, right = axes[index]
        left.set_title(f"{fid}  |  {day}  |  {len(data['original'])} matched pixels",
                       loc="left", fontsize=10.8, weight="bold")
        labels = []
        for idx, (name, color, style) in enumerate(zip(display, colors, styles)):
            left.plot(axis_ndvi, gaussian_density(data[name], axis_ndvi, NDVI_BANDWIDTH), color=color, ls=style, lw=1.8)
            if idx:
                error = data[name] - data["original"]
                right.plot(axis_error, gaussian_density(error, axis_error, ERROR_BANDWIDTH), color=color, ls=style, lw=1.8)
                short = "Partial-gap" if idx == 1 else "Blank-scene"
                labels.append(f"{short} RMSE {np.sqrt(np.mean(error ** 2)):.4f}")
        right.set_title("   |   ".join(labels), loc="left", fontsize=10.8, weight="bold")
        right.axvline(0, color="#7b8a99", ls=":", lw=1.1)
        for axis, grid in zip((left, right), (axis_ndvi, axis_error)):
            axis.spines[["right", "top"]].set_visible(False)
            axis.grid(axis="y", color="#e2e7ee", lw=.7)
            axis.set_xlim(grid[0], grid[-1])
            axis.set_ylim(bottom=0)
        left.set_ylabel("Probability density")
    axes[-1, 0].set_xlabel("NDVI")
    axes[-1, 1].set_xlabel("Restored minus withheld Landsat NDVI")
    fig.text(.085, .028, "The three examples illustrate the error shifts. The full comparison uses all 66 held-out dates.",
             fontsize=9, color="#455267")
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def run(args, output):
    report = json.loads((args.source / "run.json").read_text())
    held_out = set(report["test_dates"])
    years = [int(year) for year in report["annual_cases"]]
    for year, expected in report["input_sha256"].items():
        with (args.cache / f"clayton_{year}.npz").open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected reflectance cache for {year}")
    ridge, boosting, history = train(args.cache, held_out, args.workers, years=years, blank_target=True)
    if tuple(report["training_dates"]) != ridge.training_dates or report["training_pixel_dates"] != ridge.training_pixel_dates:
        raise RuntimeError("The two training variants differ in the supervised dates or support count")
    if history != report["training_audit"]:
        raise RuntimeError("The two training variants differ in training dates, reference dates, or counts")
    for year in history.values():
        if held_out.intersection(year["available_dates"]):
            raise RuntimeError("A test date entered the training observation pool")
    ridge.save(output / "ridge_blank.npz")
    dump(boosting, output / "boosting_blank.joblib", compress=3)

    with args.examples.open(newline="") as src:
        picks = [(row["field_id"], row["date"]) for row in csv.DictReader(src)]
    _, fields = read_fields(args.source / "fields.gpkg")
    rows, examples = [], {}
    for year in years:
        images = read_landsat(args.cache, year)
        restorer = Restorer({day: a for day, a in images.items() if day not in held_out}, ridge, boosting)
        for case in report["annual_cases"][str(year)]:
            day = case["date"]
            dummy = np.full_like(images[day], np.nan)
            estimates, origins, details = restorer.run(day, dummy)
            if details["temporal_dates"] != case["temporal_dates"] or details["reference_date"] != case["reference_date"]:
                raise RuntimeError(f"Inference inputs changed on {day}")
            if held_out.intersection(details["temporal_dates"]) or details["reference_date"] in held_out:
                raise RuntimeError(f"A held-out acquisition entered the inference inputs on {day}")
            src = args.source / "dates" / day
            truth = read_band(src / "01_original_NDVI.tif")
            np.testing.assert_array_equal(truth, ndvi(images[day])[0])
            views = {
                "temporal": ndvi(estimates["temporal"])[0],
                "ridge_partial": read_band(src / "02_ridge_original_mask.tif"),
                "boosting_partial": read_band(src / "03_boosting_original_mask.tif"),
                "ridge_blank": ndvi(estimates["ridge"])[0],
                "boosting_blank": ndvi(estimates["boosting"])[0],
            }
            prior_support = read_band(src / "07_common_field_score_mask.tif") == 1
            all_support = prior_support & np.isfinite(truth) & np.logical_and.reduce(
                [np.isfinite(values) for values in views.values()]
            )
            for fid, field in fields.items():
                use = field & all_support
                reference = truth[use]
                data = {k: array[use] for k, array in views.items()}
                for method, values in data.items():
                    row = {"date": day, "year": year, "field_id": fid, "method": method,
                           "previously_scored_pixels": int((field & prior_support).sum()),
                           "scored_pixels": int(use.sum()),
                           "original_mean": float(reference.mean()) if use.any() else None,
                           "original_sd": float(reference.std()) if use.any() else None,
                           "reference_date": case["reference_date"], **measure(values, reference)}
                    rows.append(row)
                if (fid, day) in picks:
                    examples[fid, day] = {"original": reference, **data}
        print(f"{year}: scored every test date on common model support", flush=True)
    summary = []
    for fid in (*fields, "all"):
        for method in METHODS:
            selected = [row for row in rows if row["method"] == method and (fid == "all" or row["field_id"] == fid)]
            summary.append({"field_id": fid, "method": method, **pooled(selected)})
    write_csv(output / "all_field_date_diagnostics.csv", rows)
    write_csv(output / "pooled_model_comparison.csv", summary)
    write_csv(output / "three_example_diagnostics.csv", [r for r in rows if (r["field_id"], r["date"]) in picks])
    draw_examples(output / "blank_scene_density_examples.png", [(f, d, examples[f, d]) for f, d in picks])
    result = {"held_out_dates": sorted(held_out), "training_dates": list(ridge.training_dates),
              "training_pixel_dates": ridge.training_pixel_dates, "training_audit_equal": True,
              "paired_scoring": "Same pixels for temporal and both versions of ridge and boosting",
              "test_scope": "Exploratory comparison on the already examined set of cloudy holdouts",
              "results": summary}
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CLOUDY)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--examples", type=Path, default=COMPARISON / "selected_examples_boosting_beats_both.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Choose a fresh output directory and a positive worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".blank_scene_fit_", dir=args.output.parent) as temporary:
        work = Path(temporary) / args.output.name
        work.mkdir()
        with threadpool_limits(limits=args.workers):
            run(args, work)
        work.rename(args.output)
