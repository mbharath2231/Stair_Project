#!/usr/bin/env python3
"""Benchmark ridge-anchored NDVI boosting on the fixed Clayton Landsat holdouts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from joblib import dump
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import Restorer, read_fields, save_image, sha
from scripts.collect_ndvi_inputs import SPRING_FALL_CACHE
from scripts.compare_nonlinear_spatial import validation_ridge
from scripts.export_ndvi_timeseries import write_csv
from scripts.review_cloud_mask_holdout import read_band
from scripts.run_acquisition_holdout import FULL_GRID, collect_training, read_landsat
from scripts.run_clear_chip_holdout import DEFAULT_OUTPUT as BASELINE, METHODS as CONTROLS
from scripts.tune_blank_boosting import date_blocks, development_cases, fingerprint
from stair.history_model import HistoryCorrection
from stair.ndvi import ndvi
from stair.ndvi_boosting import fit_residual_model, ridge_training_targets
from stair.nonlinear_spatial import design

DEFAULT_OUTPUT = BASELINE.with_name("clayton_ndvi_neighborhood_boosting")
DEVELOPMENT_YEARS = (2010, 2017, 2021, 2025)
CORRECTION_WEIGHTS = (0., .2, .4, .6, .8, 1.)
VARIANTS = {"ndvi_spatial": "NDVI neighborhood boosting", "ndvi_local": "NDVI boosting without neighborhood features"}
METHODS = {**CONTROLS, **VARIANTS}
SEED = 20261211


def season_lengths(history):
    return [sum(case["training_pixels"] for case in block["training_cases"])
            for block in history.values() if block["training_cases"]]


def fit_models(x, y, w, lengths):
    ridge_ndvi, target = ridge_training_targets(x, y, w, lengths)
    return {key: fit_residual_model(x, ridge_ndvi, target, w, spatial=key == "ndvi_spatial") for key in VARIANTS}


def corrected(ridge_ndvi, residual, weight):
    return np.clip(ridge_ndvi + weight * residual, -1., 1.)


def calibrate(cache, held_out, masks, x, y, w, history, *, years=DEVELOPMENT_YEARS):
    chosen, rows, folds = {}, [], []
    ledger = date_blocks(history)
    for year in years:
        train_dates = [(day, start + n) for day, start, n in ledger if int(day[:4]) < year]
        end = train_dates[-1][1]
        control = HistoryCorrection(validation_ridge(x[:end], y[:end], w[:end]), .001,
                                    tuple(day for day, _ in train_dates), end, "spatial")
        fit_years = {key: value for key, value in history.items() if int(key) < year}
        models = fit_models(x[:end], y[:end], w[:end], season_lengths(fit_years))
        cases = development_cases(cache, year, held_out, masks, control)
        if any(case[0] in held_out for case in cases):
            raise RuntimeError("A fixed test date entered weight calibration")
        folds.append({"year": year, "training_dates": list(control.training_dates),
                      "scored_dates": {day: len(truth) for day, truth, *_ in cases if len(truth)},
                      "unscored_dates": [day for day, truth, *_ in cases if not len(truth)]})
        for key, model in models.items():
            for day, truth, _, baseline, _, predictors in cases:
                if len(truth):
                    delta = model.residual(predictors, baseline) if predictors is not None else np.zeros(len(truth))
                    for weight in CORRECTION_WEIGHTS:
                        error = corrected(baseline, delta, weight) - truth
                        rows.append({"fold": year, "date": day, "variant": key, "weight": weight,
                                     "pixels": len(truth), "rmse": float(np.sqrt(np.mean(error**2)))})
        print(f"Development {year}: {len(folds[-1]['scored_dates'])} scored acquisitions", flush=True)
    for key in VARIANTS:
        means = {weight: float(np.mean([row["rmse"] for row in rows if row["variant"] == key
                                       and row["weight"] == weight])) for weight in CORRECTION_WEIGHTS}
        weight = min(means, key=means.__getitem__)
        chosen[key] = {"weight": weight, "development_mean_date_rmse": means[weight]}
    return chosen, rows, folds


def metrics(observed, prediction, mask):
    error = (prediction.astype(np.float64) - observed)
    paired = error[mask]
    differences = []
    for axis in (0, 1):
        a, b = (slice(1, None), slice(None, -1))
        left = (a, slice(None)) if axis == 0 else (slice(None), a)
        right = (b, slice(None)) if axis == 0 else (slice(None), b)
        differences.append((error[left] - error[right])[mask[left] & mask[right]])
    edges = np.concatenate(differences)
    return {"rmse": float(np.sqrt(np.mean(paired**2))) if len(paired) else None,
            "mae": float(np.abs(paired).mean()) if len(paired) else None,
            "bias": float(paired.mean()) if len(paired) else None,
            "gradient_rmse": float(np.sqrt(np.mean(edges**2))) if len(edges) else None}


def draw_scene(output, day, observed, current, candidate, common, fields, row):
    from matplotlib import pyplot as plt

    delta = np.where(common, np.abs(current - observed) - np.abs(candidate - observed), np.nan)
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 4.05))
    fig.subplots_adjust(left=.018, right=.982, bottom=.22, top=.76, wspace=.12)
    fig.suptitle(f"Clayton | Landsat input withheld | {day}", fontsize=15, fontweight="bold", y=.97)
    fig.text(.5, .875, f"{row['matched_pixels']:,} identical observed pixels", ha="center", fontsize=10)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#e2e7eb")
    titles = ("Observed Landsat", f"Reflectance boosting\nRMSE {row['boosting_rmse']:.5f}",
              f"NDVI boosting\nRMSE {row['ndvi_spatial_rmse']:.5f}")
    for ax, values, title in zip(axes[:3], (observed, current, candidate), titles):
        rendered = ax.imshow(values, cmap=cmap, vmin=-.2, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
    err = axes[-1].imshow(delta, cmap=plt.get_cmap("RdBu").with_extremes(bad="#e2e7eb"),
                          vmin=-.06, vmax=.06, interpolation="nearest")
    axes[-1].set_title("NDVI error reduction", fontsize=10)
    for ax in axes:
        ax.contour(fields, levels=[.5], colors="#fff9a4", linewidths=.55)
        ax.set_axis_off()
    fig.colorbar(rendered, cax=fig.add_axes([.14, .15, .47, .033]), orientation="horizontal", label="NDVI")
    fig.colorbar(err, cax=fig.add_axes([.78, .15, .17, .033]), orientation="horizontal",
                 ticks=[-.06, 0, .06], label="Positive favors NDVI boosting")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def evaluate(cache, baseline, report, ridge, models, calibration, fields, output):
    dates = set(report["test_dates"])
    rows, cases = [], []
    for year in report["test_years"]:
        images = {day: im for day, im in read_landsat(cache, year).items() if day not in dates}
        restorer = Restorer(images, ridge, ridge)
        for previous in (case for case in report["cases"] if case["date"][:4] == str(year)):
            day = previous["date"]
            source = baseline / "dates" / day
            folder = output / "dates" / day
            folder.mkdir(parents=True)
            for key in ("original_NDVI", "paired_original_NDVI", "score_mask", "comparison_support",
                        *(f"{name}_NDVI" for name in CONTROLS)):
                shutil.copy2(source / f"{key}.tif", folder / f"{key}.tif")
            observed = read_band(source / "original_NDVI.tif")
            common = read_band(source / "score_mask.tif") == 1
            values = {key: read_band(source / f"{key}_NDVI.tif") for key in CONTROLS}
            bands = np.full((2, *observed.shape), np.nan)
            restored, _, audit = restorer.run(day, bands)
            reference = audit["reference_date"]
            if dates.intersection(audit["temporal_dates"]) or reference in dates or reference != previous["reference_date"]:
                raise RuntimeError(f"Landsat inputs differ from the baseline split on {day}")
            anchor = values["ridge"]
            np.testing.assert_allclose(ndvi(restored["ridge"])[0][common], anchor[common], rtol=0, atol=1e-6)
            valid = np.isfinite(anchor)
            predictors = design(restored["temporal"], images[reference], day, spatial=True)[:, valid].T if reference else None
            for key, model in models.items():
                output_ndvi = anchor.copy()
                if predictors is not None:
                    output_ndvi[valid] = corrected(anchor[valid], model.residual(predictors, anchor[valid]),
                                                   calibration[key]["weight"])
                values[key] = output_ndvi
                save_image(folder / f"{key}_NDVI.tif", output_ndvi, FULL_GRID, [VARIANTS[key]], date=day)
            if not all(np.isfinite(image[common]).all() for image in values.values()):
                raise RuntimeError(f"A method lost matched pixels on {day}")
            case = {key: previous[key] for key in ("date", "observed_pixels", "chip_pixels", "matched_pixels",
                                                  "full_reference", "full_reconstruction")}
            row = case.copy()
            for name, image in values.items():
                row.update({f"{name}_{key}": value for key, value in metrics(observed, image, common).items()})
            for key in CONTROLS:
                np.testing.assert_allclose(row[f"{key}_rmse"], previous[f"{key}_rmse"], atol=1e-7, rtol=0)
            draw_scene(folder / "comparison.png", day, observed, values["boosting"], values["ndvi_spatial"],
                       common, fields, row)
            rows.append(row)
            cases.append({**case, **audit})
    return rows, cases


def paired_summary(rows, comparators=(*CONTROLS, "ndvi_local")):
    result = {}
    for name in comparators:
        by_year = defaultdict(list)
        for row in rows:
            by_year[row["date"][:4]].append(row["ndvi_spatial_rmse"] - row[f"{name}_rmse"])
        delta = np.concatenate(list(by_year.values()))
        blocks = np.array([(sum(block), len(block)) for block in by_year.values()])
        rng = np.random.default_rng(SEED)
        bootstrap = blocks[rng.integers(len(blocks), size=(5000, len(blocks)))].sum(axis=1)
        result[name] = {"mean_rmse_change": float(delta.mean()), "median_rmse_change": float(np.median(delta)),
                        "year_block_interval_95": np.quantile(bootstrap[:, 0] / bootstrap[:, 1], [.025, .975]).tolist(),
                        "wins": int((delta < -1e-7).sum()), "ties": int((np.abs(delta) <= 1e-7).sum()),
                        "losses": int((delta > 1e-7).sum())}
    return result


def draw_scores(output, rows):
    from matplotlib import pyplot as plt

    positions = np.arange(len(rows))
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Clayton | Paired change in NDVI RMSE for each withheld acquisition", fontweight="bold")
    comparison = {"boosting": "reflectance neighborhood boosting", "ndvi_local": "NDVI boosting without neighborhoods"}
    colors = ("#257985", "#8057a0")
    for axis, method, color in zip(axes, comparison, colors):
        errors = np.array([row[f"{method}_rmse"] - row["ndvi_spatial_rmse"] for row in rows])
        axis.scatter(positions, errors, color=color, s=19)
        axis.axhline(0, linewidth=1, color="#657483")
        axis.set_ylabel("Comparator − NDVI RMSE")
        axis.set_title(f"Compared with {comparison[method]}", fontsize=10, loc="left")
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    ticks = list(range(1, len(rows), 9))
    axes[1].set_xticks(ticks, [rows[i]["date"][:4] for i in ticks])
    axes[1].set_xlabel("Acquisition year  |  Positive values favor NDVI neighborhood boosting")
    fig.savefig(output / "paired_date_rmse.png", dpi=170)
    plt.close(fig)


def run(cache, baseline, output, workers):
    manifest = baseline / "run.json"
    report = json.loads(manifest.read_text())
    if report["comparison_type"] != "clear chip annual holdout":
        raise ValueError("Use the original clear-chip holdout benchmark")
    held_out = set(report["test_dates"])
    for year in report["test_years"]:
        if fingerprint(cache / f"clayton_{year}.npz") != report["training_cache_sha256"][str(year)]:
            raise ValueError(f"Source Landsat cache differs for {year}")
    shutil.copy2(baseline / "fields.gpkg", output / "fields.gpkg")
    _, masks = read_fields(output / "fields.gpkg")
    fields = np.logical_or.reduce(tuple(masks.values()))
    ridge, x, y, w, history = collect_training(cache, held_out, years=report["test_years"], blank_target=True)
    if history != report["training_audit"] or list(ridge.training_dates) != report["training_dates"]:
        raise ValueError("The new models must use the same training data as the comparator")
    if any(held_out.intersection(block["available_dates"]) for block in history.values()):
        raise RuntimeError("A withheld acquisition entered training")
    calibration, dev_rows, folds = calibrate(cache, held_out, {"chip": np.ones_like(fields)}, x, y, w, history)
    write_csv(output / "development_scores.csv", dev_rows)
    (output / "calibration.json").write_text(json.dumps({"selected": calibration, "folds": folds}, indent=2) + "\n")
    print(f"Locked weights before scoring fixed holdouts: {calibration}", flush=True)
    models = fit_models(x, y, w, season_lengths(history))
    dump({"models": models, "calibration": calibration}, output / "ndvi_boosters.joblib", compress=3)
    rows, cases = evaluate(cache, baseline, report, ridge, models, calibration, fields, output)
    write_csv(output / "rmse_by_date.csv", rows)
    draw_scores(output, rows)
    complete = [row for row in rows if row["full_reference"] and row["full_reconstruction"]]
    result = {"comparison_type": "ndvi residual boosting", "methods": METHODS,
              "cases": cases, "test_dates": sorted(held_out), "test_years": report["test_years"],
              "support_classes": report["support_classes"], "baseline_manifest_sha256": sha(manifest),
              "training_dates": report["training_dates"], "training_pixels": ridge.training_pixel_dates,
              "paired_all_dates": paired_summary(rows), "paired_complete_dates": paired_summary(complete)}
    (output / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["paired_all_dates"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a fresh output directory and a positive worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".ndvi_boost_") as temp:
        work = Path(temp) / args.output.name
        work.mkdir()
        with threadpool_limits(limits=args.workers):
            run(args.cache, args.baseline, work, args.workers)
        work.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
