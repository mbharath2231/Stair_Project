#!/usr/bin/env python3
"""Check NDVI boosting on later Clayton acquisitions outside the recent test lists."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import Restorer, read_fields
from scripts.collect_ndvi_inputs import SPRING_FALL_CACHE
from scripts.evaluate_cloud_replay_modis import DEFAULT_OUTPUT as REPLAY_OUTPUT, archived_split, select_targets
from scripts.evaluate_ndvi_boosting import (
    BASELINE, DEFAULT_OUTPUT as BENCHMARK, calibrate, corrected, draw_scene, fit_models,
    metrics, paired_summary, season_lengths,
)
from scripts.export_ndvi_timeseries import write_csv
from scripts.run_acquisition_holdout import collect_training, read_landsat
from stair.ndvi import ndvi
from stair.nonlinear_spatial import design, fit_model

TRAIN_YEARS = tuple(range(2005, 2021))
DEVELOPMENT_YEARS = (2021, 2022, 2023)
TEST_YEARS = (2024, 2025, 2026)
DEFAULT_OUTPUT = BENCHMARK.with_name("clayton_ndvi_boosting_forward_check")
COMPARATORS = ("temporal", "ridge", "boosting", "ndvi_local")


def previous_targets():
    dates = archived_split()
    dates.update(json.loads((BASELINE / "run.json").read_text())["test_dates"])
    for value in json.loads((BASELINE / "calibration.json").read_text())["development_folds"].values():
        dates.update(value["development_dates"])
        dates.update(value.get("no_common_prediction_dates", []))
    for fold in json.loads((BENCHMARK / "calibration.json").read_text())["folds"]:
        dates.update(fold["scored_dates"])
        dates.update(fold["unscored_dates"])
    replay = json.loads((REPLAY_OUTPUT / "run.json").read_text())
    dates.update(case["date"] for case in replay["cases"])
    dates.update(replay["development_dates"])
    return dates


def evaluate(cache, selected, ridge, boosting, candidates, calibration, fields, output):
    rows, unscored = [], []
    for year, targets in selected.items():
        landsat = read_landsat(cache, year)
        allowed = {day: im for day, im in landsat.items() if day not in targets}
        restorer = Restorer(allowed, ridge, boosting)
        for day in targets:
            truth = ndvi(landsat[day])[0]
            estimates, _, audit = restorer.run(day, np.full_like(landsat[day], np.nan))
            reference = audit["reference_date"]
            if set(targets).intersection(audit["temporal_dates"]) or reference in targets:
                raise RuntimeError(f"Withheld Landsat pixels entered the forward check on {day}")
            values = {key: ndvi(estimates[key])[0] for key in ("temporal", "ridge", "boosting")}
            anchor = values["ridge"]
            valid = np.isfinite(anchor)
            predictors = design(estimates["temporal"], allowed[reference], day, spatial=True)[:, valid].T if reference else None
            for key, candidate in candidates.items():
                result = anchor.copy()
                if predictors is not None:
                    result[valid] = corrected(anchor[valid], candidate.residual(predictors, anchor[valid]),
                                              calibration[key]["weight"])
                values[key] = result
            common = np.isfinite(truth) & np.logical_and.reduce([np.isfinite(im) for im in values.values()])
            if not common.any():
                unscored.append(day)
                continue
            row = {"date": day, "matched_pixels": int(common.sum()), "observed_pixels": int(np.isfinite(truth).sum()),
                   "reference_date": reference}
            for name, image in values.items():
                row.update({f"{name}_{metric}": value for metric, value in metrics(truth, image, common).items()})
            draw_scene(output / f"{day}_comparison.png", day, truth, values["boosting"], values["ndvi_spatial"],
                       common, fields, row)
            rows.append(row)
    return rows, unscored


def run(cache, output, workers):
    _, fields = read_fields(BASELINE / "fields.gpkg")
    whole_fields = np.logical_or.reduce(tuple(fields.values()))
    excluded = previous_targets()
    selected = {year: select_targets(read_landsat(cache, year), whole_fields, year, excluded) for year in TEST_YEARS}
    held_out = {day for dates in selected.values() for day in dates}
    if len(held_out) < 6 or excluded.intersection(held_out):
        raise ValueError("Insufficient new acquisitions for the chronological check")
    ridge, x, y, w, history = collect_training(cache, held_out, years=TRAIN_YEARS, blank_target=True)
    calibration, development, folds = calibrate(
        cache, held_out, {"chip": np.ones_like(whole_fields)}, x, y, w, history, years=DEVELOPMENT_YEARS)
    plan = {"training_years": TRAIN_YEARS, "training_dates": ridge.training_dates,
            "development_years": DEVELOPMENT_YEARS, "development_folds": folds, "test_years": TEST_YEARS,
            "locked_calibration": calibration, "test_dates": selected, "previous_targets_excluded": sorted(excluded)}
    (output / "split_and_calibration.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    write_csv(output / "development_scores.csv", development)
    print(f"Locked weights before scoring {len(held_out)} later acquisitions: {calibration}", flush=True)
    boosting = fit_model("spatial_boosting", x, y, w, workers)
    candidates = fit_models(x, y, w, season_lengths(history))
    rows, unscored = evaluate(cache, selected, ridge, boosting, candidates, calibration, whole_fields, output)
    write_csv(output / "rmse_by_date.csv", rows)
    summary = {"scored_dates": len(rows), "unscored_dates": unscored, "paired": paired_summary(rows, COMPARATORS)}
    (output / "run.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a fresh output directory and a positive worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".ndvi_forward_") as temp:
        work = Path(temp) / args.output.name
        work.mkdir()
        with threadpool_limits(limits=args.workers):
            run(args.cache, work, args.workers)
        work.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
