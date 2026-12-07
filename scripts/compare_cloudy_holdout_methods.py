#!/usr/bin/env python3
"""Find illustrative boosting wins while retaining every cloudy holdout comparison."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import COLORS, read_fields
from scripts.collect_ndvi_inputs import SPRING_FALL_CACHE
from scripts.export_annual_holdout_sheets import read_band
from scripts.export_ndvi_timeseries import write_csv
from scripts.run_acquisition_holdout import WINDOW, read_landsat
from scripts.run_cloudy_acquisition_density import DEFAULT_OUTPUT as CLOUDY, NDVI_BANDWIDTH, ERROR_BANDWIDTH
from scripts.run_watershed_fusion import restore
from stair.holdout_density import gaussian_density
from stair.ndvi import ndvi
from stair.temporal import interpolate_temporal_numpy

OUTPUT = CLOUDY.parent / "clayton_cloudy_boosting_benchmark"
METHODS = ("temporal", "ridge", "boosting")
TIE_TOLERANCE = 1e-7


def compare(a, b):
    if abs(a - b) <= TIE_TOLERANCE:
        return "tie"
    return "win" if a < b else "loss"


def row_scores(errors):
    counts = {len(values) for values in errors.values()}
    if len(counts) != 1:
        raise ValueError("All methods must be scored on the same number of pixels")
    count = counts.pop()
    row = {"matched_pixels": count}
    for name in METHODS:
        sse = float(np.square(errors[name]).sum())
        row[f"{name}_squared_error_sum"] = sse
        row[f"{name}_rmse"] = float(np.sqrt(sse / count)) if count else None
    return row


def rankings(row):
    return {
        f"boosting_vs_{name}": compare(row["boosting_rmse"], row[f"{name}_rmse"])
        if row["matched_pixels"] else "unscored"
        for name in ("ridge", "temporal")
    }


def pooled(rows):
    n = sum(r["matched_pixels"] for r in rows)
    result = {"matched_pixels": n}
    for name in METHODS:
        sse = sum(r[f"{name}_squared_error_sum"] for r in rows)
        result[f"{name}_squared_error_sum"] = sse
        result[f"{name}_rmse"] = float(np.sqrt(sse / n)) if n else None
    return {**result, **rankings(result)}


def example_figure(path, picks, samples):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(picks), 2, figsize=(12.7, 8.7), squeeze=False)
    fig.subplots_adjust(left=.08, right=.97, bottom=.115, top=.80, wspace=.23, hspace=.8)
    fig.text(.08, .96, "Where neighborhood boosting improved the reconstruction", va="top",
             fontsize=19, weight="bold", color="#172435")
    fig.text(.08, .902, "One illustrative holdout per field, selected after comparing the full test set.",
             fontsize=11, color="#455267")
    titles = {"original": "Original Landsat", "temporal": "Temporal", "ridge": "Ridge", "boosting": "Boosting"}
    styles = {"original": "-", "temporal": ":", "ridge": "--", "boosting": "-."}
    fig.legend(handles=[Line2D([0], [0], color=COLORS[m], lw=1.8, ls=styles[m], label=title)
                        for m, title in titles.items()], loc="upper left", bbox_to_anchor=(.073, .881),
               ncols=4, frameon=False)
    combined = [samples[r["date"], r["field_id"]] for r in picks]
    low = min(v.min() for group in combined for v in group.values()) - .16
    high = max(v.max() for group in combined for v in group.values()) + .16
    extent = max(float(np.max(np.abs(g[k] - g["original"]))) for g in combined for k in METHODS) + .1
    grid = np.linspace(low, high, 601)
    error_grid = np.linspace(-extent, extent, 601)
    for index, (row, data) in enumerate(zip(picks, combined)):
        left, right = axes[index]
        for method in titles:
            left.plot(grid, gaussian_density(data[method], grid, NDVI_BANDWIDTH),
                      color=COLORS[method], ls=styles[method], lw=1.8)
        for method in METHODS:
            right.plot(error_grid, gaussian_density(data[method] - data["original"], error_grid, ERROR_BANDWIDTH),
                       color=COLORS[method], ls=styles[method], lw=1.8)
        right.axvline(0, color="#778899", ls=":", lw=1)
        left.set_title(f"{row['field_id']}  |  {row['date']}  |  {row['matched_pixels']:,} matched pixels",
                       loc="left", fontsize=10.7, weight="bold")
        right.set_title("RMSE   " + "   |   ".join(f"{titles[m]} {row[f'{m}_rmse']:.4f}" for m in METHODS),
                        loc="left", fontsize=10.2, weight="bold")
        left.set_ylabel("Probability density")
        if index == len(picks) - 1:
            left.set_xlabel("NDVI")
            right.set_xlabel("Restored minus original NDVI")
        for ax, x in ((left, grid), (right, error_grid)):
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#e0e6ee", lw=.7)
            ax.spines[["right", "top"]].set_visible(False)
    fig.text(.08, .028, "Every curve uses the same scored pixels. See the complete benchmark for performance across all dates.",
             fontsize=9.3, color="#455267")
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def run(source, cache, output):
    report = json.loads((source / "run.json").read_text())
    held_out = set(report["test_dates"])
    with (source / "matched_metrics_by_date_and_field.csv").open(newline="") as stream:
        existing = {(r["date"], r["field_id"]): r for r in csv.DictReader(stream)}
    _, masks = read_fields(source / "fields.gpkg")
    rows, samples = [], {}
    for year, cases in report["annual_cases"].items():
        images = read_landsat(cache, int(year))
        for case in cases:
            day = case["date"]
            inputs = case["temporal_dates"]
            if held_out.intersection(inputs):
                raise ValueError(f"Temporal inputs contain a held-out acquisition on {day}")
            dummy = np.full_like(images[day], np.nan)
            temporal = interpolate_temporal_numpy(np.stack([images[key] for key in inputs]), inputs,
                                                   day, dummy, max_distance_days=WINDOW).filled
            global_fill, adaptive, _ = restore(dummy, temporal, images.get(case["reference_date"]))
            np.testing.assert_array_equal(global_fill, temporal)
            np.testing.assert_array_equal(adaptive, temporal)
            path = source / "dates" / day
            original = read_band(path / "01_original_NDVI.tif")
            estimates = {
                "temporal": ndvi(temporal)[0],
                "ridge": read_band(path / "02_ridge_original_mask.tif"),
                "boosting": read_band(path / "03_boosting_original_mask.tif"),
            }
            common = read_band(path / "07_common_field_score_mask.tif") == 1
            if any(not np.isfinite(image[common]).all() for image in (original, estimates["ridge"], estimates["boosting"])):
                raise ValueError(f"A learned method cannot be scored on the original paired mask on {day}")
            for fid, field in masks.items():
                pair = field & common
                count = int(pair.sum())
                pair_scores = {name: float(np.sqrt(np.mean(np.square(estimates[name][pair] - original[pair]))))
                               if count else None for name in ("ridge", "boosting")}
                expected = existing[day, fid]
                if int(expected["matched_pixels"]) != count or (count and any(
                    not np.isclose(pair_scores[m], float(expected[f"{m}_rmse"]), atol=TIE_TOLERANCE, rtol=0)
                    for m in ("ridge", "boosting")
                )):
                    raise ValueError(f"The saved source score and matched raster disagree for {day}, {fid}")
                use = pair & np.isfinite(estimates["temporal"])
                data = {"original": original[use], **{name: a[use] for name, a in estimates.items()}}
                samples[day, fid] = data
                score = row_scores({name: data[name] - data["original"] for name in METHODS})
                row = {"date": day, "field_id": fid, "reference_date": case["reference_date"],
                       "cloud_pixels": int(expected["cloud_pixels"]), "shadow_pixels": int(expected["shadow_pixels"]),
                       "original_two_model_matched_pixels": count,
                       "ridge_rmse_original_pair_mask": pair_scores["ridge"],
                       "boosting_rmse_original_pair_mask": pair_scores["boosting"],
                       "boosting_vs_ridge_original_pair_mask": compare(pair_scores["boosting"], pair_scores["ridge"])
                       if count else "unscored",
                       "all_pixels_direct_for_both": bool(count and all(int(expected[f"{m}_direct_pixels"]) == count
                                                                      for m in ("ridge", "boosting"))), **score}
                rows.append({**row, **rankings(row)})
    write_csv(output / "all_field_date_scores.csv", rows)
    daily = [{"date": day, **pooled([row for row in rows if row["date"] == day])} for day in sorted(held_out)]
    write_csv(output / "all_date_scores_pooled_across_fields.csv", daily)
    winning_dates = [row for row in daily if row["boosting_vs_ridge"] == "win"]
    if winning_dates:
        write_csv(output / "dates_boosting_beats_ridge.csv", winning_dates)
    wins = [row for row in rows if row["boosting_vs_ridge_original_pair_mask"] == "win"]
    if wins:
        write_csv(output / "field_dates_boosting_beats_ridge.csv", wins)
    picks = []
    for fid in masks:
        candidates = [r for r in wins if r["field_id"] == fid and r["boosting_vs_ridge"] == "win"
                      and r["boosting_vs_temporal"] == "win" and r["all_pixels_direct_for_both"]
                      and r["cloud_pixels"] + r["shadow_pixels"] > 0]
        if candidates:
            picks.append(max(candidates, key=lambda r: min(r["temporal_rmse"], r["ridge_rmse"]) - r["boosting_rmse"]))
    if picks:
        write_csv(output / "selected_examples_boosting_beats_both.csv", picks)
        example_figure(output / "selected_boosting_examples.png", picks, samples)
    by_field = [{"field_id": fid, **pooled([r for r in rows if r["field_id"] == fid])} for fid in masks]
    write_csv(output / "pooled_scores_by_field.csv", by_field)

    def counts(entries):
        return {name: {outcome: sum(row[f"boosting_vs_{name}"] == outcome for row in entries)
                       for outcome in ("win", "tie", "loss", "unscored")} for name in ("ridge", "temporal")}

    summary = {"holdout_dates": len(daily), "field_dates": len(rows),
               "field_date_counts": counts(rows), "date_counts_pooled_across_fields": counts(daily),
               "original_two_model_pixels": sum(r["original_two_model_matched_pixels"] for r in rows),
               "shared_three_method_pixels": sum(r["matched_pixels"] for r in rows),
               "boosting_vs_ridge_original_pair_mask": {
                   outcome: sum(r["boosting_vs_ridge_original_pair_mask"] == outcome for r in rows)
                   for outcome in ("win", "tie", "loss", "unscored")
               },
               "dates_boosting_beats_both": sum(r["boosting_vs_ridge"] == r["boosting_vs_temporal"] == "win" for r in daily),
               "field_dates_boosting_beats_both": sum(r["boosting_vs_ridge"] == r["boosting_vs_temporal"] == "win" for r in rows),
               "by_field": by_field, "examples": picks, "global_and_adaptive_equal_temporal_on_every_date": True}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CLOUDY)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".boosting_benchmark_", dir=args.output.parent) as temporary:
        work = Path(temporary) / args.output.name
        work.mkdir()
        run(args.source, args.cache, work)
        work.rename(args.output)
