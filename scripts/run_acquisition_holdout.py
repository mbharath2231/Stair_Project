#!/usr/bin/env python3
"""Refit the Clayton models without three Landsat dates and reconstruct blank acquisitions."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from joblib import dump
from rasterio.windows import Window
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import METHODS, Restorer, error_scores, read_fields, save_image, window_for
from scripts.collect_ndvi_inputs import GRID, SPRING_FALL_CACHE
from scripts.compare_spatial_history import scenarios_for_images
from scripts.export_ndvi_timeseries import write_csv
from scripts.export_stair_stages import WINDOW
from scripts.run_daily_ndvi import read_cache
from stair.history_model import RidgeFit
from stair.ndvi import ndvi
from stair.nonlinear_spatial import BASE_COLUMNS, design, fit_model

DEFAULT_FIELDS = ROOT / "outputs/field_validation/clayton_2025_large_fields/candidate_fields.gpkg"
DEFAULT_MODEL_MANIFEST = ROOT / "data/ndvi_inputs/field_models_2025/run.json"
DEFAULT_OUTPUT = ROOT / "outputs/field_validation/clayton_2024_acquisition_holdout"
# Fixed from clear 2024 dates already used to train the archived models, spanning the season.
DEFAULT_DATES = ("2024-05-23", "2024-08-03", "2024-09-20")
PREDICTORS = tuple(name for name in METHODS if name != "original")
FULL_GRID = Window(0, 0, *GRID["dimensions"])


def read_landsat(cache, year):
    _, images, _ = read_cache(cache / f"clayton_{year}.npz", year)
    return images


def collect_training(cache, held_out, *, years=range(2005, 2025), blank_target=False):
    ridge = RidgeFit(input_source="spatial")
    features, residuals, weights = [], [], []
    history = {}
    for year in years:
        images = {day: values for day, values in read_landsat(cache, year).items() if day not in held_out}
        skipped = []
        cases = []
        for day, _, mask, truth, observed, reference, ref_day, _, stages in scenarios_for_images(
            images, ("cloud",), skipped, blank_target=blank_target
        ):
            if blank_target and not np.isnan(observed).all():
                raise RuntimeError(f"A blank-target training example contains target pixels on {day}")
            adaptive = stages["adaptive"]
            predictors = design(adaptive, reference, day, spatial=True)
            eligible = mask & np.isfinite(truth).all(axis=0) & np.isfinite(predictors[:BASE_COLUMNS]).all(axis=0)
            count = int(eligible.sum())
            if not count:
                continue
            selected = predictors[:, eligible].T
            if not np.isfinite(selected).all():
                raise ValueError(f"Incomplete neighborhood features on {day}")
            ridge.add(day, adaptive, reference, np.where(eligible, truth, np.nan))
            features.append(selected)
            residuals.append((truth[:, eligible] - adaptive[:, eligible]).T)
            weights.append(np.full(count, 1 / count))
            cases.append({"date": day, "reference_date": ref_day, "training_pixels": count})
        history[str(year)] = {"available_dates": sorted(images), "training_cases": cases, "skipped": skipped}
        print(f"{year}: prepared {len(cases)} eligible training acquisitions", flush=True)
    return ridge.finish(), np.concatenate(features), np.concatenate(residuals), np.concatenate(weights), history


def train(cache, held_out, workers, *, years=range(2005, 2025), blank_target=False):
    ridge, features, residuals, weights, history = collect_training(
        cache, held_out, years=years, blank_target=blank_target)
    print("Fitting ridge and neighborhood histogram gradient boosting", flush=True)
    boosting = fit_model("spatial_boosting", features, residuals, weights, workers)
    return ridge, boosting, history


def export_date(folder, day, truth_reflectance, dummy, predictions, origins, masks, *, export_reflectance=False):
    def save(name, image, bands, **tags):
        save_image(folder / f"{name}.tif", np.asarray(image, dtype=np.float32), FULL_GRID, bands, date=day, **tags)

    save("withheld_reflectance", truth_reflectance, ["Observed NIR", "Observed Red"], role="Scoring only")
    save("dummy_reflectance", dummy, ["Blank NIR", "Blank Red"], role="Prediction input: all NoData")
    if export_reflectance:
        for name in ("temporal", "ridge", "boosting"):
            save(f"{name}_reflectance", predictions[name], ["Reconstructed NIR", "Reconstructed Red"],
                 role=METHODS[name])
    truth = ndvi(truth_reflectance)[0]
    values = {name: ndvi(image)[0] for name, image in predictions.items() if name in PREDICTORS}
    save("truth_NDVI", truth, ["Withheld Landsat NDVI"], role="Scoring only")
    save("dummy_NDVI", ndvi(dummy)[0], ["Blank target NDVI"], role="All NoData")
    for name, image in values.items():
        save(f"{name}_NDVI", image, [METHODS[name]])
    for name, flags in origins.items():
        save(f"{name}_origin", flags, ["Prediction origin"],
             codes="0 unresolved; 2 nominal model; 3 ridge fallback; 4 adaptive fallback")

    field_cells = np.logical_or.reduce(tuple(masks.values()))
    common = field_cells & np.isfinite(truth) & np.logical_and.reduce([np.isfinite(v) for v in values.values()])
    save("score_mask", common, ["1 scored, 0 excluded"], role="Identical scoring support for all methods")
    rows, errors = [], {}
    for name, image in values.items():
        error = np.where(common, image - truth, np.nan)
        errors[name] = error
        save(f"{name}_error", error, ["Restored minus withheld NDVI"], units="NDVI")
        flags = origins.get(name, np.zeros_like(common))
        for fid, mask in masks.items():
            scored = common & mask
            valid = int(np.isfinite(image[mask]).sum())
            truth_valid = int(np.isfinite(truth[mask]).sum())
            stats = error_scores(truth, image, scored)
            rows.append({
                "date": day, "field_id": fid, "method": name, "field_pixels": int(mask.sum()),
                "valid_pixels": valid, "truth_valid_pixels": truth_valid, "common_scored_pixels": int(scored.sum()),
                "truth_mean": float(truth[mask].mean()) if truth_valid == mask.sum() else None,
                "truth_mean_on_scored_pixels": float(truth[scored].mean()) if scored.any() else None,
                "restored_mean_on_scored_pixels": float(image[scored].mean()) if scored.any() else None,
                "restored_mean": float(image[mask].mean()) if valid == mask.sum() else None,
                "field_mean_error": float(error[mask].mean()) if scored.sum() == mask.sum() else None,
                "squared_error_sum": float(np.square(error[scored]).sum()),
                "rmse": stats["rmse"], "mae": stats["mae"], "bias": stats["bias"],
                "nominal_scored_pixels": int((scored & (flags == 2)).sum()),
                "fallback_scored_pixels": int((scored & ((flags == 3) | (flags == 4))).sum()),
            })
    return rows, truth, values, errors


def summarize(rows, masks, *, allow_empty=False):
    summary = []
    for fid, mask in masks.items():
        for method in PREDICTORS:
            selected = [row for row in rows if row["field_id"] == fid and row["method"] == method]
            n = sum(row["common_scored_pixels"] for row in selected)
            if not n and not allow_empty:
                raise ValueError(f"No paired scores for {fid}, {method}")
            field_errors = [row["field_mean_error"] for row in selected if row["field_mean_error"] is not None]
            summary.append({
                "field_id": fid, "method": method, "test_dates": len(selected),
                "possible_pixel_dates": len(selected) * int(mask.sum()), "scored_pixel_dates": n,
                "dates_with_scores": sum(row["common_scored_pixels"] > 0 for row in selected),
                "truth_pixel_dates": sum(row["truth_valid_pixels"] for row in selected),
                "pixel_rmse": float(np.sqrt(sum(row["squared_error_sum"] for row in selected) / n)) if n else None,
                "pixel_mae": sum(row["mae"] * row["common_scored_pixels"] for row in selected
                                 if row["mae"] is not None) / n if n else None,
                "pixel_bias": sum(row["bias"] * row["common_scored_pixels"] for row in selected
                                  if row["bias"] is not None) / n if n else None,
                "complete_field_dates": len(field_errors),
                "field_mean_rmse": float(np.sqrt(np.mean(np.square(field_errors)))) if field_errors else None,
                "nominal_scored_pixels": sum(row["nominal_scored_pixels"] for row in selected),
                "fallback_scored_pixels": sum(row["fallback_scored_pixels"] for row in selected),
            })
    return summary


def draw_panels(output, day, truth, values, errors, masks, *, partial_truth=False):
    from matplotlib import pyplot as plt

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e0e4e9")
    error_cmap = plt.get_cmap("RdBu_r").copy()
    error_cmap.set_bad("#e0e4e9")
    titles = ("Withheld original", "Blank target (NoData)", "Temporal", "Ridge", "Boosting",
              "Ridge minus observed", "Boosting minus observed")
    fig, axes = plt.subplots(len(masks), len(titles), figsize=(17, 7.7), squeeze=False, layout="constrained")
    for row, (fid, mask) in enumerate(masks.items()):
        slices = window_for(mask, margin=2).toslices()
        panels = [truth, np.full_like(truth, np.nan), values["temporal"], values["ridge"], values["boosting"],
                  errors["ridge"], errors["boosting"]]
        for column, (ax, image) in enumerate(zip(axes[row], panels)):
            is_error = column >= 5
            rendered = ax.imshow(np.where(mask, image, np.nan)[slices], interpolation="nearest",
                                 cmap=error_cmap if is_error else cmap, vmin=-.2, vmax=.2 if is_error else 1)
            if is_error:
                error_legend = rendered
            else:
                ndvi_legend = rendered
            if row == 0:
                ax.set_title(titles[column], fontsize=10)
            if column == 0:
                ax.set_ylabel(fid, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    note = ("Partial Landsat reference | Errors available only on pixels with valid observations and predictions"
            if partial_truth else "Global and adaptive correction use the temporal estimate for a blank Landsat target")
    fig.suptitle(f"Clayton | Whole Landsat date withheld | {day}\n{note}")
    fig.colorbar(ndvi_legend, ax=axes[:, :5].ravel().tolist(), location="bottom", shrink=.65, label="NDVI")
    fig.colorbar(error_legend, ax=axes[:, 5:].ravel().tolist(), location="bottom", shrink=.85, label="NDVI error")
    fig.savefig(output / f"comparison_{day}.png", dpi=155)
    plt.close(fig)


def run(args, output):
    import sklearn

    fields, masks = read_fields(args.fields)
    archived = json.loads(args.model_manifest.read_text())
    original_dates = set(archived["training"]["twenty_full"]["dates"])
    held_out = sorted(set(args.dates))
    if len(held_out) not in (2, 3) or not set(held_out) <= original_dates:
        raise ValueError("Supply two or three distinct dates from the original 2005–2024 training targets")
    checksums = {}
    for year in range(2005, 2025):
        with (args.cache / f"clayton_{year}.npz").open("rb") as stream:
            checksums[str(year)] = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksums[str(year)] != archived["input_sha256"][str(year)]:
            raise ValueError(f"Input cache for {year} differs from the archived training data")
    test_years = {date.fromisoformat(day).year for day in held_out}
    test_data = {year: read_landsat(args.cache, year) for year in test_years}
    for day in held_out:
        images = test_data[date.fromisoformat(day).year]
        source = images[day]
        if not (np.isfinite(source).all() and all(np.isfinite(ndvi(source)[0][mask]).all() for mask in masks.values())):
            raise ValueError(f"{day} is not a complete clear acquisition on the study grid and fields")
    ridge, boosting, history = train(args.cache, set(held_out), args.workers)
    if not set(ridge.training_dates) <= original_dates - set(held_out):
        raise ValueError("Unexpected supervised training date")
    ridge.save(output / "ridge.npz")
    dump(boosting, output / "boosting.joblib", compress=3)
    fields.to_file(output / "fields.gpkg", layer="fields")
    rows, cases = [], []
    for day in held_out:
        images = test_data[date.fromisoformat(day).year]
        predictor_images = {key: image for key, image in images.items() if key not in held_out}
        dummy = np.full((2, GRID["dimensions"][1], GRID["dimensions"][0]), np.nan, dtype=np.float32)
        predictions, origins, details = Restorer(predictor_images, ridge, boosting).run(day, dummy)
        if details["reference_date"] is None:
            raise ValueError(f"No independent spatial reference for {day}")
        if details["spatial"].get("fallback") != "temporal":
            raise ValueError("A wholly blank target must use temporal fallback for spatial offsets")
        for name in ("global", "adaptive"):
            np.testing.assert_array_equal(predictions[name], predictions["temporal"])
        original = images[day]
        metrics, truth, values, errors = export_date(output / "dates" / day, day, original, dummy, predictions, origins, masks)
        rows.extend(metrics)
        cases.append({"date": day, **details, "target_input_valid_pixels": 0,
                      "withheld_chip_valid_reflectance_pixels": int(np.isfinite(original).all(axis=0).sum())})
        draw_panels(output, day, truth, values, errors, masks)
        print(f"{day}: reconstructed blank acquisition and scored the withheld observations", flush=True)
    summary = summarize(rows, masks)
    write_csv(output / "per_field_date_metrics.csv", rows)
    write_csv(output / "summary_by_field.csv", summary)
    report = {
        "grid": GRID, "test_dates": held_out, "windows_days_per_side": WINDOW, "cases": cases,
        "fields": [{"field_id": fid, "pixels": int(mask.sum())} for fid, mask in masks.items()],
        "original_training_targets": len(original_dates), "training_dates": list(ridge.training_dates),
        "training_targets_lost_after_exclusion": sorted(original_dates - set(held_out) - set(ridge.training_dates)),
        "training_pixel_dates": ridge.training_pixel_dates, "training_audit": history,
        "sklearn_version": sklearn.__version__, "training_cache_sha256": checksums,
        "model_settings": {"ridge_penalty": ridge.ridge, "boosting_algorithm": boosting.algorithm,
                           "boosting_estimator": boosting.estimator.estimators_[0].get_params()},
        "method": "Existing cloud-mask training recipe refit after calendar-date exclusion from all source images",
        "prediction": "Retrospective blank-scene test on the Clayton grid; all held-out dates excluded from prediction inputs",
        "field_boundaries": "2025 candidate polygons reused as fixed spatial footprints for 2024 NDVI",
        "summary": summary,
    }
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "README.txt").write_text(
        "CLAYTON | THREE WITHHELD LANDSAT ACQUISITIONS\n\n"
        f"Test dates: {', '.join(held_out)}. Each was a training target of the archived models "
        "and had all 27,889 reflectance pixels clear on the study grid.\n"
        f"Ridge and neighborhood histogram gradient boosting were refit on {len(ridge.training_dates)} "
        f"eligible acquisition dates ({ridge.training_pixel_dates:,} training pixel-dates).\n"
        "The held-out acquisitions were removed before creating all training labels, temporal features and references.\n"
        "At prediction, all target pixels in both reflectance bands are missing. The dummy rasters contain only NoData.\n"
        "Temporal interpolation uses earlier and later available Landsat acquisitions, excluding all held-out dates.\n"
        "The nearby independent spatial reference is available to the learned models. Global and adaptive "
        "offsets both retain temporal interpolation since there are zero clear target pixels to fit offsets.\n"
        "Models use settings from the existing experiment. Training cloud masks usually leave some target pixels "
        "visible, so this intentionally tests a harder missing-acquisition scenario.\n"
        "The original acquisitions are used for scoring. Compare restored and withheld NDVI on identical "
        "pixels inside each field. The summary pools squared pixel errors over dates before taking the square root.\n"
        "The three tests measure performance on these dates and polygons. Later acquisitions are available "
        "to the retrospective pipeline. The 2025 polygon crop labels do not establish crop type in 2024.\n\n"
        "Open acquisition_holdout.qgz in QGIS. Each date has original and dummy Landsat, reconstructed NDVI, "
        "score masks, origin flags and signed error maps. Error = restored minus withheld NDVI.\n"
        "Project layouts contain comparisons for all three fields. per_field_date_metrics.csv reports each case "
        "and summary_by_field.csv reports the pooled pixel RMSE and field-mean RMSE separately.\n"
        "run.json lists training membership, nearby prediction inputs, model settings and historical input hashes.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--fields", type=Path, default=DEFAULT_FIELDS)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--dates", nargs="+", default=DEFAULT_DATES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a fresh output directory and at least one worker")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".acquisition_holdout_", dir=args.output.parent) as temporary:
        work = Path(temporary) / args.output.name
        work.mkdir()
        with threadpool_limits(limits=args.workers):
            run(args, work)
        work.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
