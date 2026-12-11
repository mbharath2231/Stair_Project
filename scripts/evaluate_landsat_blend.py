#!/usr/bin/env python3
"""Calibrate a convex NDVI blend and review the original cloudy Landsat holdouts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import read_fields, save_image, sha
from scripts.collect_ndvi_inputs import SPRING_FALL_CACHE
from scripts.compare_nonlinear_spatial import validation_ridge
from scripts.export_ndvi_timeseries import write_csv
from scripts.review_cloud_mask_holdout import (
    DEFAULT_OUTPUT as MASKED_OUTPUT, PREDICTORS, draw_date, read_band, score,
)
from scripts.run_acquisition_holdout import FULL_GRID, collect_training
from scripts.run_annual_acquisition_holdout import MODERATE_OUTPUT
from scripts.tune_blank_boosting import date_blocks, development_cases, fingerprint, score_development
from stair.history_model import HistoryCorrection
from stair.nonlinear_spatial import fit_model

DEFAULT_OUTPUT = MASKED_OUTPUT.with_name("clayton_2005_2026_cloud_mask_hybrid")
DEVELOPMENT_YEARS = (2009, 2010, 2013, 2017, 2019, 2021, 2023, 2025)
METHODS = tuple(PREDICTORS)
HYBRID = {**PREDICTORS, "hybrid": "Calibrated NDVI blend"}
BLENDS = {"ridge and boosting": (1, 2), "three methods": (0, 1, 2)}
BOOTSTRAP_SEED = 20261209


def development_errors(cache, report, masks, workers):
    held_out = set(report["test_dates"])
    years = report["test_years"]
    for year in years:
        if fingerprint(cache / f"clayton_{year}.npz") != report["training_cache_sha256"][str(year)]:
            raise ValueError(f"Source observation cache differs from the holdout on {year}")
    ridge, x, y, w, history = collect_training(cache, held_out, years=years, blank_target=True)
    if history != report["training_audit"] or list(ridge.training_dates) != report["training_dates"]:
        raise ValueError("Development examples do not match the original training audit")
    return forward_development(cache, held_out, masks, x, y, w, history, workers)


def forward_development(cache, held_out, masks, x, y, w, history, workers):
    """Use earlier-year base fits to score dates outside the joint test set."""
    blocks = date_blocks(history)
    results, folds = {}, {}
    for year in DEVELOPMENT_YEARS:
        prior = [(day, start + n) for day, start, n in blocks if int(day[:4]) < year]
        end = prior[-1][1]
        dates = tuple(day for day, _ in prior)
        control = HistoryCorrection(validation_ridge(x[:end], y[:end], w[:end]), .001, dates, end, "spatial")
        boosting = fit_model("spatial_boosting", x[:end], y[:end], w[:end], workers)
        cases = development_cases(cache, year, held_out, masks, control)
        if held_out.intersection(case[0] for case in cases):
            raise ValueError(f"The test set entered the calibration fold on {year}")
        folded = score_development(boosting, cases)
        cursor = 0
        by_date = {}
        unsupported = []
        for day, observed, temporal, linear, *_ in cases:
            n = len(observed)
            if n == 0:
                unsupported.append(day)
                continue
            by_date[day] = np.column_stack((temporal - observed, linear - observed, folded[cursor:cursor + n]))
            cursor += n
        if cursor != len(folded):
            raise ValueError(f"Development predictions do not cover the recorded pixels in {year}")
        if not by_date:
            raise ValueError(f"No common development pixels in {year}")
        results[year] = by_date
        folds[year] = {"training_dates": dates, "training_pixel_dates": end,
                       "development_dates": {day: len(values) for day, values in by_date.items()}}
        if unsupported:
            folds[year]["no_common_prediction_dates"] = unsupported
        print(f"Development {year}: {len(by_date)} acquisitions and {cursor:,} matched field pixels", flush=True)
    return results, folds


def fit_weights(cases, columns):
    """Minimize date-balanced mean squared error with weights on the simplex."""
    gram = np.mean([errors.T @ errors / len(errors) for errors in cases], axis=0)
    gram = gram[np.ix_(columns, columns)]
    size = len(columns)
    solution = minimize(lambda weights: float(weights @ gram @ weights),
                        np.full(size, 1.0 / size), jac=lambda weights: 2 * gram @ weights,
                        bounds=[(0., 1.)] * size,
                        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.,
                                     "jac": lambda weights: np.ones(size)},
                        method="SLSQP", options={"ftol": 1e-13})
    if not solution.success:
        raise RuntimeError(f"Blend optimisation failed: {solution.message}")
    weights = np.zeros(len(METHODS))
    weights[list(columns)] = np.maximum(solution.x, 0)
    return weights / weights.sum()


def calibrate(blocks):
    all_cases = [values for block in blocks.values() for values in block.values()]
    candidates = {}
    for name, columns in BLENDS.items():
        losses = []
        for year, validation in blocks.items():
            fit = [values for key, fold in blocks.items() if key != year for values in fold.values()]
            weights = fit_weights(fit, columns)
            losses.extend(float(np.sqrt(np.mean((errors @ weights) ** 2))) for errors in validation.values())
        candidates[name] = {"mean_acquisition_rmse": float(np.mean(losses)),
                            "weights": dict(zip(METHODS, fit_weights(all_cases, columns).tolist()))}
    selected = min(candidates, key=lambda name: round(candidates[name]["mean_acquisition_rmse"], 9))
    return selected, candidates


def summarize(rows):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    result = {}
    for label, group in (("all dates", rows), ("moderate", [row for row in rows if row["cloud_class"] == "moderate"])):
        stats = {
            "dates": len(group),
            "median_acquisition_rmse": {key: float(np.median([r[f"{key}_rmse"] for r in group])) for key in HYBRID},
            "hybrid_beats_all": sum(r["hybrid_rmse"] < min(r[f"{m}_rmse"] for m in METHODS) - 1e-7 for r in group),
            "paired": {},
        }
        for method in METHODS:
            by_year = defaultdict(list)
            delta = []
            for row in group:
                diff = row["hybrid_rmse"] - row[f"{method}_rmse"]
                by_year[row["date"][:4]].append(diff)
                delta.append(diff)
            blocks = np.array([(sum(values), len(values)) for values in by_year.values()])
            samples = blocks[rng.integers(len(blocks), size=(5000, len(blocks)))].sum(axis=1)
            stats["paired"][method] = {
                "wins": sum(d < -1e-7 for d in delta), "losses": sum(d > 1e-7 for d in delta),
                "ties": sum(abs(d) <= 1e-7 for d in delta),
                "mean_rmse_change": float(np.mean(delta)), "median_rmse_change": float(np.median(delta)),
                "mean_change_year_block_95_percent_interval": np.quantile(samples[:, 0] / samples[:, 1], [.025, .975]).tolist(),
            }
        result[label] = stats
    return result


def plot_date_changes(output, rows):
    from datetime import date
    from matplotlib import dates as mdates, pyplot as plt

    dates = [date.fromisoformat(row["date"]) for row in rows]
    moderate = np.array([row["cloud_class"] == "moderate" for row in rows])
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.7), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Clayton | Individual Landsat acquisitions\nRMSE improvement from the calibrated NDVI blend")
    for axis, key, title, color in zip(axes, ("ridge", "boosting"), ("Linear ridge", "Neighborhood boosting"),
                                      ("#357589", "#a4613c")):
        changes = np.array([-row[f"hybrid_minus_{key}"] for row in rows])
        axis.scatter(np.array(dates)[moderate], changes[moderate], color=color, s=24, label="Moderately cloudy")
        axis.scatter(np.array(dates)[~moderate], changes[~moderate], facecolor="none", edgecolor=color, s=26,
                     label="Outside moderate range")
        axis.axhline(0, color="#687481", linewidth=1)
        axis.set_title(f"Compared with {title.lower()}", loc="left", fontsize=10)
        axis.set_ylabel("Reference − blend RMSE")
        axis.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, loc="best", ncol=2)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Acquisition year")
    fig.savefig(output / "rmse_change_by_date.png", dpi=175)
    plt.close(fig)


def export_review(source, output, report, masks, weights):
    with (source / "rmse_by_date.csv").open(newline="", encoding="utf-8") as stream:
        previous = {(r["date"], r["method"]): r for r in csv.DictReader(stream)}
    fields = np.logical_or.reduce(tuple(masks.values()))
    shutil.copy2(source / "fields.gpkg", output / "fields.gpkg")
    rows, per_field = [], []
    for case in report["cases"]:
        day = case["date"]
        past, folder = source / "dates" / day, output / "dates" / day
        folder.mkdir(parents=True)
        for name in (*METHODS, "original", "paired_original"):
            shutil.copy2(past / f"{name}_NDVI.tif", folder / f"{name}_NDVI.tif")
        for name in ("score_mask", "withheld_cloud_shadow", "comparison_support"):
            shutil.copy2(past / f"{name}.tif", folder / f"{name}.tif")
        original = read_band(folder / "original_NDVI.tif")
        common = read_band(folder / "score_mask.tif") == 1
        status = read_band(folder / "comparison_support.tif")
        predictions = {key: read_band(folder / f"{key}_NDVI.tif") for key in METHODS}
        hybrid = np.einsum("m,mij->ij", weights, np.stack(list(predictions.values()))).astype(np.float32)
        np.testing.assert_array_equal(np.isfinite(hybrid), status == 1, err_msg=day)
        save_image(folder / "hybrid_NDVI.tif", hybrid, FULL_GRID, ["NDVI blend on paired clear pixels"])
        predictions["hybrid"] = hybrid
        scores = {key: score(original, values, common)["rmse"] for key, values in predictions.items()}
        for key in METHODS:
            np.testing.assert_allclose(scores[key], float(previous[day, key]["rmse"]), atol=1e-7, rtol=0)
        if np.any(common & ~fields):
            raise ValueError(f"Scoring pixel outside study fields on {day}")
        rows.append({"date": day, "cloud_class": case["cloud_class"], "matched_pixels": int(common.sum()),
                     **{f"{key}_rmse": val for key, val in scores.items()},
                     "hybrid_minus_ridge": scores["hybrid"] - scores["ridge"],
                     "hybrid_minus_boosting": scores["hybrid"] - scores["boosting"]})
        for fid, mask in masks.items():
            per_field.append({"date": day, "field_id": fid, "matched_pixels": int((common & mask).sum()),
                              **{f"{key}_rmse": score(original, values, common & mask)["rmse"]
                                 for key, values in predictions.items()}})
        draw_date(folder / "comparison.png", case, original, predictions, status, fields, scores, methods=HYBRID)
    write_csv(output / "rmse_by_date.csv", rows)
    write_csv(output / "rmse_by_field_and_date.csv", per_field)
    return rows


def run(cache, baseline, masked, output, workers):
    manifest = baseline / "run.json"
    report = json.loads(manifest.read_text(encoding="utf-8"))
    review = json.loads((masked / "run.json").read_text(encoding="utf-8"))
    if review["source_run_sha256"] != sha(manifest):
        raise ValueError("Masked review and training manifest came from different holdout runs")
    _, masks = read_fields(masked / "fields.gpkg")
    dev, folds = development_errors(cache, report, masks, workers)
    selected, choices = calibrate(dev)
    selected_weights = choices[selected]["weights"]
    weights = np.array([selected_weights[key] for key in METHODS])
    calibration = {"selected": selected, "candidates": choices, "development_folds": folds,
                   "excluded_outer_test_dates": report["test_dates"]}
    (output / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    print(f"Locked calibrated NDVI blend: {selected_weights}", flush=True)
    rows = export_review(masked, output, review, masks, weights)
    plot_date_changes(output, rows)
    review.pop("pooled_rmse", None)
    review.update(methods=HYBRID, hybrid_calibration=selected_weights, comparison_summary=summarize(rows))
    (output / "run.json").write_text(json.dumps(review, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--baseline", type=Path, default=MODERATE_OUTPUT)
    parser.add_argument("--masked", type=Path, default=MASKED_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a fresh output directory and a positive worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".landsat_blend_") as temporary:
        work = Path(temporary) / args.output.name
        work.mkdir()
        with threadpool_limits(limits=args.workers):
            run(args.cache, args.baseline, args.masked, work, args.workers)
        work.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
