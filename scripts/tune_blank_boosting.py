#!/usr/bin/env python3
"""Tune neighborhood boosting for blank Landsat acquisitions on forward year blocks."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from joblib import dump
import numpy as np
import rasterio
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import Restorer, read_fields, save_image
from scripts.collect_ndvi_inputs import SPRING_FALL_CACHE
from scripts.compare_nonlinear_spatial import ndvi_rows, validation_ridge
from scripts.export_ndvi_timeseries import write_csv
from scripts.run_acquisition_holdout import FULL_GRID, collect_training, read_landsat
from scripts.run_annual_acquisition_holdout import EXACT_THREE_OUTPUT, select_year
from stair.field_analysis import apply_gap_model
from stair.history_model import HistoryCorrection
from stair.holdout_density import density_panel
from stair.ndvi import ndvi
from stair.nonlinear_spatial import design, fit_model

DEFAULT_OUTPUT = EXACT_THREE_OUTPUT.with_name("clayton_blank_boosting_tuning")
DEVELOPMENT_YEARS = (2010, 2017, 2021, 2025)
PIXELS_PER_TRAINING_DATE = 1200
SEED = 20261209
SETTINGS = {
    "default": {},
    "shallow": {"max_leaf_nodes": 9, "max_iter": 60, "min_samples_leaf": 240, "l2_regularization": 8},
    "regularized": {"max_leaf_nodes": 15, "max_iter": 65, "learning_rate": .05,
                    "min_samples_leaf": 240, "l2_regularization": 8},
    "conservative": {"max_leaf_nodes": 7, "max_iter": 40, "learning_rate": .04,
                     "min_samples_leaf": 420, "l2_regularization": 16},
}
WEIGHTS = (.25, .50, .75, 1.0)
LABELS = {
    "temporal": "Temporal interpolation", "ridge": "Ridge",
    "boosting": "Current boosting", "tuned": "Tuned boosting",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def date_blocks(history):
    dates, start = [], 0
    for season in history.values():
        for item in season["training_cases"]:
            count = item["training_pixels"]
            dates.append((item["date"], start, count))
            start += count
    return dates


def sample_training_rows(blocks):
    rng = np.random.default_rng(SEED)
    rows, dates, weights = [], [], []
    for day, start, count in blocks:
        n = min(count, PIXELS_PER_TRAINING_DATE)
        rows.append(start + rng.choice(count, n, replace=False))
        dates.extend([day] * n)
        weights.append(np.full(n, 1 / n))
    return np.concatenate(rows), np.array(dates), np.concatenate(weights)


def development_cases(cache, year, held_out, masks, ridge):
    images = {day: image for day, image in read_landsat(cache, year).items() if day not in held_out}
    selected, _ = select_year(images, year, masks, set(), exact_three=True)
    validation = {case["date"] for case in selected}
    allowed = {day: image for day, image in images.items() if day not in validation}
    restorer = Restorer(allowed, ridge, ridge)
    fields = np.logical_or.reduce(tuple(masks.values()))
    cases = []
    for case in selected:
        day = case["date"]
        truth = ndvi(images[day])[0]
        values, _, audit = restorer.run(day, np.full_like(images[day], np.nan))
        if (held_out | validation).intersection(audit["temporal_dates"]) or audit["reference_date"] in held_out | validation:
            raise ValueError(f"Development input leaked for {day}")
        base = values["adaptive"]
        temporal = ndvi(base)[0]
        linear = ndvi(values["ridge"])[0]
        common = fields & np.isfinite(truth) & np.isfinite(temporal) & np.isfinite(linear)
        ref = allowed.get(audit["reference_date"])
        predictors = design(base, ref, day, spatial=True)[:, common].T if ref is not None else None
        cases.append((day, truth[common], temporal[common], linear[common], base[:, common].T, predictors))
    return cases


def score_development(model, cases):
    errors = []
    for _, observed, _, linear, base, predictors in cases:
        result = linear.copy()
        if predictors is not None:
            use = np.isfinite(predictors).all(axis=1)
            if use.any():
                estimate = ndvi_rows(model.predict_rows(predictors[use], base[use]))
                result[use] = np.where(np.isfinite(estimate), estimate, result[use])
        errors.append(result - observed)
    return np.concatenate(errors)


def tune(cache, held_out, masks, blocks, features, residuals, weights, workers):
    sampled, sampled_dates, sampled_weights = sample_training_rows(blocks)
    full_dates = np.repeat([day for day, _, _ in blocks], [count for _, _, count in blocks])
    rows, folds = [], []
    for year in DEVELOPMENT_YEARS:
        cutoff = f"{year}-01-01"
        prior = full_dates < cutoff
        control = HistoryCorrection(validation_ridge(features[prior], residuals[prior], weights[prior]),
                                    .001, tuple(np.unique(full_dates[prior])), int(prior.sum()), "spatial")
        cases = development_cases(cache, year, held_out, masks, control)
        n = sum(len(item[1]) for item in cases)
        if not n:
            raise ValueError(f"No shared development pixels in {year}")
        use = sampled_dates < cutoff
        sample = sampled[use]
        x, y, w = features[sample], residuals[sample], sampled_weights[use]
        folds.append({"year": year, "dates": [item[0] for item in cases], "scored_pixel_dates": n,
                      "development_fit_dates": len(np.unique(sampled_dates[use])),
                      "development_fit_pixel_dates": len(sample),
                      "temporal_rmse": float(np.sqrt(sum(np.square(case[2] - case[1]).sum() for case in cases) / n)),
                      "ridge_rmse": float(np.sqrt(sum(np.square(case[3] - case[1]).sum() for case in cases) / n))})
        for name, settings in SETTINGS.items():
            model = fit_model("spatial_boosting", x, y, w, workers, boosting_settings=settings)
            for weight in WEIGHTS:
                errors = score_development(replace(model, correction_weight=weight), cases)
                rows.append({"year": year, "configuration": name, "correction_weight": weight,
                             "scored_pixel_dates": n, "sse": float(np.dot(errors, errors)),
                             "rmse": float(np.sqrt(np.mean(errors ** 2)))})
            print(f"Development {year}: {name}, {n:,} paired pixels", flush=True)
    pooled = []
    for name in SETTINGS:
        for weight in WEIGHTS:
            chosen = [row for row in rows if row["configuration"] == name and row["correction_weight"] == weight]
            pooled.append({"configuration": name, "correction_weight": weight,
                           "rmse": float(np.sqrt(sum(row["sse"] for row in chosen)
                                                / sum(row["scored_pixel_dates"] for row in chosen)))})
    return min(pooled, key=lambda row: row["rmse"]), rows, pooled, folds


def raster(path, bands=1):
    with rasterio.open(path) as item:
        return item.read(bands, masked=True).filled(np.nan)


def summarize_errors(values):
    if not len(values):
        return {"pixels": 0, "rmse": None, "mae": None, "bias": None}
    return {"pixels": len(values), "rmse": float(np.sqrt(np.mean(values**2))),
            "mae": float(np.abs(values).mean()), "bias": float(values.mean())}


def evaluate(cache, baseline, report, output, model):
    rows, paired = [], []
    with (baseline / "pooled_date_metrics.csv").open(newline="", encoding="utf-8") as source:
        previous = {(row["date"], row["method"]): row for row in csv.DictReader(source)}
    reference_pool = {}
    for case in report["cases"]:
        day = case["date"]
        year = int(day[:4])
        if year not in reference_pool:
            reference_pool = {year: read_landsat(cache, year)}
        source, target = baseline / "dates" / day, output / "dates" / day
        reference_day = case["reference_date"]
        if reference_day in report["test_dates"]:
            raise ValueError(f"A withheld reference entered evaluation on {day}")
        adaptive = raster(source / "temporal_reflectance.tif", (1, 2))
        ridge = raster(source / "ridge_reflectance.tif", (1, 2))
        estimate, direct = apply_gap_model(model, adaptive, reference_pool[year].get(reference_day), day,
                                           np.ones(adaptive.shape[1:], dtype=bool), ridge)
        truth = raster(source / "truth_NDVI.tif")
        common = raster(source / "score_mask.tif") == 1
        values = {name: raster(source / f"{name}_NDVI.tif") for name in ("temporal", "ridge", "boosting")}
        values["tuned"] = ndvi(estimate)[0].astype(np.float32)
        if np.any(np.isfinite(ndvi(ridge)[0]) & ~np.isfinite(values["tuned"])):
            raise ValueError(f"Tuning lost valid ridge fallback pixels on {day}")
        errors = {name: values[name][common].astype(float) - truth[common] for name in LABELS}
        for name, scores in errors.items():
            stats = summarize_errors(scores)
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite paired scores on {day}: {name}")
            if name != "tuned":
                expected = previous[day, name]
                if stats["pixels"] != int(expected["scored_pixel_dates"]):
                    raise ValueError(f"Archived scoring support changed on {day}: {name}")
                if len(scores):
                    np.testing.assert_allclose(stats["rmse"], float(expected["rmse"]), atol=1e-7, rtol=0)
            rows.append({"date": day, "year": year, "partial_truth": case["partial_truth"],
                         "method": name, **stats})
        paired.append((day, errors))
        target.mkdir(parents=True)
        for file in ("truth_NDVI.tif", "temporal_NDVI.tif", "ridge_NDVI.tif", "boosting_NDVI.tif", "score_mask.tif"):
            shutil.copy2(source / file, target / file)
        if "cloud_class" in case:
            shutil.copy2(source / "withheld_cloud_shadow.tif", target / "withheld_cloud_shadow.tif")
        gain = np.full(truth.shape, np.nan)
        gain[common] = np.abs(errors["boosting"]) - np.abs(errors["tuned"])
        signed_error = np.full(truth.shape, np.nan)
        signed_error[common] = errors["tuned"]
        save_image(target / "tuned_NDVI.tif", values["tuned"], FULL_GRID, ["Tuned boosting NDVI"])
        save_image(target / "tuned_reflectance.tif", estimate, FULL_GRID, ["Reconstructed NIR", "Reconstructed Red"])
        save_image(target / "tuned_error.tif", signed_error, FULL_GRID, ["Tuned minus withheld NDVI"])
        save_image(target / "absolute_error_improvement.tif", gain, FULL_GRID, ["Current minus tuned absolute error"])
        save_image(target / "tuned_direct.tif", direct, FULL_GRID, ["1 direct learner, 0 fallback or unresolved"])
    return rows, paired


def paired_interval(paired, competitor):
    by_year = {}
    for day, errors in paired:
        if not len(errors["tuned"]):
            continue
        counts = by_year.setdefault(day[:4], np.zeros(3))
        counts += len(errors["tuned"]), np.dot(errors["tuned"], errors["tuned"]), np.dot(errors[competitor], errors[competitor])
    blocks = np.stack(list(by_year.values()))
    rng = np.random.default_rng(SEED)
    draws = blocks[rng.integers(len(blocks), size=(5000, len(blocks)))].sum(axis=1)
    delta = np.sqrt(draws[:, 1] / draws[:, 0]) - np.sqrt(draws[:, 2] / draws[:, 0])
    return np.quantile(delta, [.025, .975]).tolist()


def plot_results(output, paired, pooled, rows, example_dates=None, *, same_boosting=False):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    colors = ("#617386", "#3B7795", "#BC6037", "#23765E")
    control, candidate = ("ridge", "boosting") if same_boosting else ("boosting", "tuned")
    control_label, candidate_label = LABELS[control], LABELS[candidate]
    display = [m for m in LABELS if m != "tuned" or not same_boosting]
    model_colors = dict(zip(LABELS, colors))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5), gridspec_kw={"width_ratios": [1, 1.6]})
    fig.subplots_adjust(left=.16, right=.98, top=.77, bottom=.18, wspace=.35)
    fig.text(.10, .93, f"Reconstruction error on {len(paired)} withheld Landsat acquisitions", fontsize=18, weight="bold")
    fig.text(.10, .86, "Clayton 2005–2026   |   Same observed NDVI pixels and coverage for every method", fontsize=10)
    left.barh(display, [pooled[m]["rmse"] for m in display], color=[model_colors[m] for m in display])
    left.invert_yaxis()
    left.set_yticks(range(len(display)), [LABELS[m] for m in display])
    left.set_title("Pooled NDVI RMSE", loc="left", fontsize=12, weight="bold")
    left.set_xlim(0, max(pooled[m]["rmse"] for m in LABELS) * 1.22)
    for index, m in enumerate(display):
        val = pooled[m]["rmse"]
        left.text(val + .0012, index, f"{val:.5f}", va="center", fontsize=9)
    by_day = {m: {r["date"]: r["rmse"] for r in rows if r["method"] == m} for m in LABELS}
    for index, (day, _) in enumerate(paired):
        if by_day["tuned"][day] is None:
            continue
        change = by_day[control][day] - by_day[candidate][day]
        color = "#8D98A2" if abs(change) < 1e-7 else colors[-1] if change > 0 else colors[-2]
        right.scatter(index, change, color=color, s=16)
    right.axhline(0, linestyle="--", color="#657786", linewidth=1)
    right.set_title("Paired change by acquisition", loc="left", fontsize=12, weight="bold")
    right.set_ylabel(f"{control_label} − {candidate_label.lower()} RMSE")
    right.set_xticks(range(1, len(paired), 9), [paired[i][0][:4] for i in range(1, len(paired), 9)])
    right.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color=colors[-1], label=f"Lower error for {candidate_label.lower()}"),
        Line2D([], [], marker="o", linestyle="none", color=colors[-2], label=f"Lower error for {control_label.lower()}"),
    ], loc="upper right", frameon=False, fontsize=8)
    for ax in (left, right):
        for name in ("top", "right"):
            ax.spines[name].set_visible(False)
    note = ("Tuning selected the current boosting settings. Every dot compares boosting and ridge on one acquisition."
            if same_boosting else "Every dot compares the two boosting fits on one acquisition.")
    fig.text(.10, .055, note, fontsize=9)
    fig.savefig(output / "comparison_summary.png", dpi=175)
    plt.close(fig)

    minimum = 300 if example_dates is not None else 1000
    by_case = [(by_day[control][day] - by_day[candidate][day], day) for day, errors in paired
               if len(errors["tuned"]) >= minimum and (example_dates is None or day in example_dates)]
    examples = [max(by_case)[1], min(by_case)[1]]
    figure, axes = plt.subplots(2, 4, figsize=(13, 7.5))
    figure.subplots_adjust(left=.11, right=.98, top=.83, bottom=.14, wspace=.08, hspace=.14)
    figure.text(.11, .94, f"{candidate_label} vs {control_label.lower()} on withheld Landsat",
                fontsize=18, weight="bold")
    cohort = "moderately cloudy acquisitions" if example_dates is not None else "acquisitions"
    figure.text(.11, .887, f"Largest and smallest gains among {cohort} with at least {minimum:,} paired field pixels.",
                fontsize=10)
    for index, day in enumerate(examples):
        folder = output / "dates" / day
        truth = raster(folder / "truth_NDVI.tif")
        reference = raster(folder / f"{control}_NDVI.tif")
        prediction = raster(folder / f"{candidate}_NDVI.tif")
        common = raster(folder / "score_mask.tif") == 1
        gain = np.where(common, np.abs(reference - truth) - np.abs(prediction - truth), np.nan)
        panels = ((truth, "Observed Landsat"), (reference, control_label), (prediction, candidate_label),
                  (gain, "Change in absolute error"))
        for col, (image, title) in enumerate(panels):
            ax = axes[index, col]
            if col == 3:
                improvement = ax.imshow(image, cmap="RdBu", vmin=-.045, vmax=.045, interpolation="nearest")
            else:
                ndvi_image = ax.imshow(image, cmap="viridis", vmin=-.2, vmax=1, interpolation="nearest")
                ax.contour(common, levels=[.5], colors="white", linewidths=.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if index == 0:
                ax.set_title(title, fontsize=10, weight="bold")
        y = axes[index, 0].get_position().y0 + .16
        figure.text(.022, y, day + f"\nRMSE\n{by_day[control][day]:.5f} →\n{by_day[candidate][day]:.5f}",
                    fontsize=9, va="center")
    figure.colorbar(ndvi_image, cax=figure.add_axes([.14, .085, .52, .017]), orientation="horizontal", label="NDVI")
    figure.colorbar(improvement, cax=figure.add_axes([.78, .085, .18, .017]),
                    orientation="horizontal", label="Worse ← change → better")
    figure.savefig(output / "error_change_examples.png", dpi=175)
    plt.close(figure)
    return examples


def cloud_results(output, report, paired, masks, *, same_boosting=False):
    from matplotlib import pyplot as plt

    dates = {c["date"]: {k: c[k] for k in ("cloud_class", "cloud_shadow_fraction")} for c in report["cases"]}
    moderate = [(day, errors) for day, errors in paired if dates[day]["cloud_class"] == "moderate"]
    field = np.logical_or.reduce(tuple(masks.values()))
    coverage = []
    for day, _ in paired:
        folder = output / "dates" / day
        footprint = (raster(folder / "withheld_cloud_shadow.tif") > 0) & field
        n = int(footprint.sum())
        for method in LABELS:
            predicted = int(np.count_nonzero(np.isfinite(raster(folder / f"{method}_NDVI.tif")) & footprint))
            coverage.append({"date": day, **dates[day], "method": method, "cloud_shadow_field_pixels": n,
                             "reconstructed_cloud_shadow_field_pixels": predicted,
                             "cloud_shadow_field_coverage": predicted / n if n else None})
    write_csv(output / "original_cloud_coverage.csv", coverage)
    results = {}
    for category, group in (("all", paired), ("moderate", moderate), ("out of range", [
        (day, errors) for day, errors in paired if dates[day]["cloud_class"] != "moderate"
    ])):
        if not group:
            continue
        results[category] = {name: summarize_errors(np.concatenate([r[name] for _, r in group])) for name in LABELS}
    write_csv(output / "test_pooled_by_cloud_cohort.csv", [
        {"scope": category, "method": method, **values}
        for category, methods in results.items() for method, values in methods.items()
    ])
    if not moderate:
        return {"dates": dates, "pooled": results}
    observed = []
    for day, _ in moderate:
        folder = output / "dates" / day
        observed.append(raster(folder / "truth_NDVI.tif")[raster(folder / "score_mask.tif") == 1])
    truth = np.concatenate(observed)
    errors = {name: np.concatenate([r[name] for _, r in moderate]) for name in LABELS}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    fig.suptitle(f"Clayton | {len(moderate)} moderate-cloud Landsat holdouts\n"
                 f"20–60% QA cloud or shadow | {len(truth):,} matched observed field pixel-dates")
    colors = dict(zip(LABELS, ("#617386", "#3B7795", "#BC6037", "#23765E")))
    labels = LABELS.copy()
    if same_boosting:
        del errors["tuned"], labels["tuned"]
        labels["boosting"] = "Current and tuned boosting"
    styles = {name: {"label": label, "color": colors[name], "linewidth": 1.7} for name, label in labels.items()}
    styles["Observed"] = {"label": "Observed Landsat", "color": "#202935", "linestyle": "--", "linewidth": 1.5}
    density_panel(axes[0], {"Observed": truth, **{m: truth + v for m, v in errors.items()}}, styles)
    density_panel(axes[1], errors, styles, centered=True)
    for ax, title, label in zip(axes, ("NDVI distribution", "Paired error distribution"),
                                ("NDVI", "Predicted − observed NDVI")):
        ax.set_title(title)
        ax.set_xlabel(label)
        ax.set_ylabel("Probability density")
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(output / "moderate_cloud_density.png", dpi=170)
    plt.close(fig)
    return {"dates": dates, "pooled": results,
            "moderate_95_percent_tuned_minus_baseline_rmse_interval_by_year": {
                name: paired_interval(moderate, name) for name in ("boosting", "ridge", "temporal")
            }}


def main():
    import sklearn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=EXACT_THREE_OUTPUT)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a fresh output folder and a positive worker count")
    report = read_json(args.baseline / "run.json")
    if report["dates_per_year"] != 3 or report["training_target"] != "blank acquisition":
        raise ValueError("Expected the archived three-date annual blank-acquisition run")
    years, held_out = report["test_years"], set(report["test_dates"])
    if any(fingerprint(args.cache / f"clayton_{year}.npz") != report["training_cache_sha256"][str(year)] for year in years):
        raise ValueError("Input caches differ from the archived split")
    if sklearn.__version__ != report["sklearn_version"]:
        raise ValueError(f"Use archived scikit-learn version {report['sklearn_version']}")
    _, masks = read_fields(args.baseline / "fields.gpkg")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".boosting_tuning_") as folder, threadpool_limits(limits=args.workers):
        work = Path(folder) / args.output.name
        work.mkdir()
        ridge, x, y, w, history = collect_training(args.cache, held_out, years=years, blank_target=True)
        if history != report["training_audit"] or list(ridge.training_dates) != report["training_dates"]:
            raise ValueError("Training dates or pixel support differ from the baseline")
        if any(held_out.intersection(audit["available_dates"]) for audit in history.values()):
            raise ValueError("A test acquisition entered training")
        selected, dev_rows, candidates, folds = tune(args.cache, held_out, masks, date_blocks(history), x, y, w, args.workers)
        tune_report = {"selected": selected, "folds": folds, "settings": SETTINGS, "candidates": candidates,
                       "selection_metric": "pooled NDVI RMSE on forward development folds",
                       "fit_pixel_cap_per_development_date": PIXELS_PER_TRAINING_DATE,
                       "excluded_test_dates": sorted(held_out), "seed": SEED}
        (work / "development.json").write_text(json.dumps(tune_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_csv(work / "development_by_year.csv", dev_rows)
        print(f"Locked selection before test evaluation: {selected}", flush=True)
        model = fit_model("spatial_boosting", x, y, w, args.workers,
                          boosting_settings=SETTINGS[selected["configuration"]],
                          correction_weight=selected["correction_weight"])
        dump(model, work / "tuned_boosting.joblib", compress=3)
        shutil.copy2(args.baseline / "fields.gpkg", work / "fields.gpkg")
        test_rows, paired = evaluate(args.cache, args.baseline, report, work, model)
        pooled = {m: summarize_errors(np.concatenate([errors[m] for _, errors in paired])) for m in LABELS}
        intervals = {name: paired_interval(paired, name) for name in ("boosting", "ridge", "temporal")}
        write_csv(work / "test_by_date.csv", test_rows)
        write_csv(work / "test_pooled.csv", [{"method": m, **score} for m, score in pooled.items()])
        moderate_dates = {c["date"] for c in report["cases"] if c.get("cloud_class") == "moderate"}
        same_boosting = selected["configuration"] == "default" and selected["correction_weight"] == 1.0
        examples = plot_results(work, paired, pooled, test_rows, moderate_dates or None, same_boosting=same_boosting)
        result = {"tests": report["test_dates"], "test_years": years, "training_dates": list(ridge.training_dates),
                  "training_pixel_dates": ridge.training_pixel_dates, "sklearn_version": sklearn.__version__,
                  "selected": selected, "final_estimator_parameters": model.estimator.estimators_[0].get_params(),
                  "pooled": pooled, "95_percent_tuned_minus_baseline_rmse_interval_by_year": intervals,
                  "comparison_examples": examples, "baseline_run_sha256": fingerprint(args.baseline / "run.json")}
        if "cloud_cover_band" in report:
            result["cloud_cohort"] = cloud_results(work, report, paired, masks, same_boosting=same_boosting)
        (work / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        work.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
