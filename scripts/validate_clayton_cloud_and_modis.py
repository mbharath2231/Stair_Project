#!/usr/bin/env python3
"""Test transplanted Landsat clouds and missing acquisitions on fresh 2026 dates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from joblib import dump, load
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import COLORS, METHODS, Restorer, error_scores, read_fields, save_image, sha
from scripts.collect_ndvi_inputs import SPRING_FALL_CACHE
from scripts.export_ndvi_timeseries import write_csv
from scripts.run_acquisition_holdout import DEFAULT_FIELDS, FULL_GRID, PREDICTORS, train
from scripts.run_cloudy_acquisition_density import cloud_footprint, load_qa
from scripts.run_daily_ndvi import read_cache
from stair.field_analysis import ndvi_preserving_observed
from stair.history_model import HistoryCorrection
from stair.holdout_density import gaussian_density
from stair.ndvi import DailyNDVI, ndvi

VALIDATION = ROOT / "outputs/field_validation"
DEFAULT_OUTPUT = VALIDATION / "clayton_2026_cloud_and_modis"
MODEL_DIR = ROOT / "data/ndvi_inputs/field_models_2025"
QA = ROOT / "data/ndvi_inputs/cloud_holdout_qa/clayton_2026_qa.npz"
# Fix the cases using season, clear Landsat availability, donor geometry, and a
# mix of MODIS coverage. Use no reconstruction errors in selection.
CASES = {
    "2026-04-20": "2026-04-03",
    "2026-05-29": "2026-06-30",
    "2026-07-01": "2026-06-30",
    "2026-08-10": "2026-09-11",
    "2026-09-26": "2026-06-30",
    "2026-10-20": "2026-04-03",
}
PRIOR_TESTS = ("2026-04-03", "2026-05-21", "2026-06-07", "2026-06-15", "2026-06-30", "2026-10-13")
MODIS_METHODS = ("fusion", "same_pairs_landsat", "modis_only")
BLANK_METHODS = ("temporal", "ridge", "boosting", "stair_with_fallback")
COMPARISONS = {
    "partial_cloud": PREDICTORS,
    "missing_acquisition": BLANK_METHODS,
    "two_pair_fusion": ("fusion", "same_pairs_landsat", "temporal", "ridge", "boosting", "modis_only"),
}
LABELS = METHODS | {
    "fusion": "STAIR two-pair fusion",
    "same_pairs_landsat": "Landsat using the same anchors",
    "modis_only": "Same-day MODIS",
    "stair_with_fallback": "STAIR with fallback",
}
PALETTE = COLORS | {
    "fusion": "#7b409c",
    "same_pairs_landsat": "#62772c",
    "modis_only": "#9c774f",
    "stair_with_fallback": "#7b409c",
}
BANDWIDTHS = (.04, .025)


def fit_blank(cache, output, workers):
    models = output / "blank_models"
    models.mkdir()
    ridge, boosting, history = train(cache, set(CASES), workers, blank_target=True)
    ridge.save(models / "ridge.npz")
    dump(boosting, models / "boosting.joblib")
    (models / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
    return ridge, boosting


def score_fields(day, comparison, truth, predictions, eligible, masks, output):
    """Use one common support mask for each comparison and report native coverage."""
    methods = COMPARISONS[comparison]
    common = eligible & np.logical_and.reduce([np.isfinite(predictions[name]) for name in methods])
    rows, samples = [], {}
    for field_id, field in masks.items():
        field_eligible = eligible & field
        matched = common & field
        count = int(field_eligible.sum())
        original = truth[matched].astype(float)
        samples[field_id] = {"original": original}
        for name in methods:
            values = predictions[name]
            restored = values[matched].astype(float)
            samples[field_id][name] = restored
            supported = int((field_eligible & np.isfinite(values)).sum())
            scores = error_scores(truth.astype(float), values.astype(float), matched)
            rows.append({
                "comparison": comparison, "date": day, "field": field_id, "method": name,
                "field_pixels": int(field.sum()), "eligible_pixels": count, "supported_pixels": supported,
                "coverage": supported / count if count else None,
                **scores,
                "observed_mean": float(original.mean()) if scores["n"] else None,
                "estimated_mean": float(restored.mean()) if scores["n"] else None,
                "absolute_field_mean_error": abs(scores["bias"]) if scores["n"] else None,
                "wasserstein_ndvi": (
                    float(np.abs(np.sort(restored) - np.sort(original)).mean()) if scores["n"] else None
                ),
            })
    base = output / "dates" / day / comparison
    save_image(base / "score_mask.tif", common.astype(np.float32), FULL_GRID, ["Common scored pixels"])
    for name in methods:
        signed_error = np.where(common, predictions[name] - truth, np.nan)
        save_image(base / f"{name}_error.tif", signed_error, FULL_GRID, ["Prediction minus original NDVI"])
    return rows, samples


def summarize(rows):
    results = []
    for comparison, methods in COMPARISONS.items():
        fields = sorted({row["field"] for row in rows})
        for field in ("All", *fields):
            for name in methods:
                group = [
                    row for row in rows
                    if row["comparison"] == comparison and row["method"] == name
                    and (field == "All" or row["field"] == field)
                ]
                matched = [row for row in group if row["n"]]
                total = sum(row["eligible_pixels"] for row in group)
                supported = sum(row["supported_pixels"] for row in group)
                n = sum(row["n"] for row in matched)
                results.append({
                    "comparison": comparison, "field": field, "method": name, "eligible_pixels": total,
                    "supported_pixels": supported, "coverage": supported / total if total else None,
                    "matched_pixels": n, "matched_field_dates": len(matched),
                    "rmse": float(np.sqrt(sum(row["n"] * row["rmse"] ** 2 for row in matched) / n)) if n else None,
                    "mae": sum(row["n"] * row["mae"] for row in matched) / n if n else None,
                    "bias": sum(row["n"] * row["bias"] for row in matched) / n if n else None,
                    "mean_absolute_field_date_bias": (
                        float(np.mean([row["absolute_field_mean_error"] for row in matched])) if matched else None
                    ),
                })
    return results


def draw_densities(output, mask_fields, samples, comparison, title, methods):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(mask_fields), 2, figsize=(12, 8), squeeze=False)
    fig.subplots_adjust(left=.09, right=.98, bottom=.10, top=.80, wspace=.30, hspace=.58)
    fig.suptitle(title, x=.09, y=.975, ha="left", fontsize=18, weight="bold", color="#1d2b36")
    fig.text(.09, .908, "Clayton fields · Six withheld dates in 2026 · Same scored pixels for every curve",
             color="#455267")
    styles = ("-", "--", "-.", ":")
    plotted = ("original", *methods)
    legend = [
        Line2D([0], [0], color=PALETTE[name], lw=2, ls=styles[index % len(styles)], label=LABELS[name])
        for index, name in enumerate(plotted)
    ]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.082, .894), ncols=3, frameon=False)
    ndvi_grid = np.linspace(-.35, 1.15, 500)
    error_grid = np.linspace(-.7, .7, 500)
    for index, field in enumerate(mask_fields):
        values = {name: np.concatenate(samples[field][name]) for name in plotted}
        truth = values["original"]
        dist, residual = axes[index]
        dist.set_title(f"{field}  |  {len(truth):,} paired pixel-dates", loc="left", weight="bold")
        residual.set_title(f"{field}  |  Signed NDVI error", loc="left", weight="bold")
        for j, name in enumerate(plotted):
            style = dict(color=PALETTE[name], lw=1.8, ls=styles[j % len(styles)])
            if truth.size:
                dist.plot(ndvi_grid, gaussian_density(values[name], ndvi_grid, BANDWIDTHS[0]), **style)
                if name != "original":
                    residual.plot(error_grid, gaussian_density(values[name] - truth, error_grid, BANDWIDTHS[1]), **style)
        residual.axvline(0, color="#6b7784", lw=1, ls=":", zorder=0)
        dist.set_xlim(ndvi_grid[0], ndvi_grid[-1])
        residual.set_xlim(error_grid[0], error_grid[-1])
        dist.set_ylabel("Probability density")
        for ax in (dist, residual):
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#e3e8ed", lw=.8)
            ax.spines[["right", "top"]].set_visible(False)
    axes[-1, 0].set_xlabel("NDVI")
    axes[-1, 1].set_xlabel("Restored minus withheld Landsat NDVI")
    fig.text(.09, .025, "Gaussian KDE with bandwidth 0.04 for NDVI and 0.025 for error. Each curve has unit area.",
             fontsize=9, color="#455267")
    fig.savefig(output / f"{comparison}_density.png", dpi=175, facecolor="white")
    plt.close(fig)


def export_case(output, day, values):
    base = output / "dates" / day
    for name, image in values.items():
        image = np.asarray(image, dtype=np.float32)
        bands = ["NIR", "Red"] if image.ndim == 3 and image.shape[0] == 2 else [name]
        save_image(base / f"{name}.tif", image, FULL_GRID, bands, date=day)


def evaluate(args, output):
    cache = args.cache / "clayton_2026.npz"
    manifest, landsat, modis = read_cache(cache, 2026)
    _, masks = read_fields(args.fields)
    fields = np.logical_or.reduce(list(masks.values()))
    qa = load_qa(args.qa)
    dates = set(CASES)
    if dates.intersection(PRIOR_TESTS) or dates.intersection(CASES.values()):
        raise ValueError("Fresh holdouts must be distinct from prior test dates and mask donors")
    model_paths = {
        "ridge": args.models / "twenty_full_spatial_model.npz",
        "boosting": args.models / "twenty_full_spatial_boosting.joblib",
    }
    metadata_path = args.models / "run.json"
    metadata = json.loads(metadata_path.read_text())
    if sklearn.__version__ != metadata["sklearn_version"]:
        raise ValueError(f"Use scikit-learn {metadata['sklearn_version']} for the partial-cloud checkpoints")
    provenance = json.loads((args.models / "provenance.json").read_text())
    checksums = {item["file"]: item["sha256"] for item in provenance["files"]}
    for path in (*model_paths.values(), metadata_path):
        if sha(path) != checksums.get(path.name):
            raise ValueError(f"Checkpoint or metadata has changed: {path}")
    training = metadata["training"]["twenty_full"]["dates"]
    partial_ridge = HistoryCorrection.load(model_paths["ridge"])
    if set(partial_ridge.training_dates) != set(training) or max(training) >= "2025":
        raise ValueError("Partial-cloud checkpoints must use only the documented pre-2025 training split")

    # Retain other 2026 dates as observed references, including prior holdouts
    # from completed experiments. All six new test dates are removed jointly.
    anchors = {day: image for day, image in landsat.items() if day not in dates}
    partial = Restorer(anchors, partial_ridge, load(model_paths["boosting"]))
    blank_ridge, blank_boosting = fit_blank(args.cache, output, args.workers)
    blank = Restorer(anchors, blank_ridge, blank_boosting)
    fusion = DailyNDVI(anchors, modis)
    shutil.copy2(args.fields, output / "fields.gpkg")
    scores, support, cases = [], [], []
    samples = {comparison: {field: {} for field in masks} for comparison in COMPARISONS}
    for day, donor in CASES.items():
        original = landsat[day]
        truth = ndvi(original)[0]
        if not np.isfinite(truth[fields]).all():
            raise ValueError(f"{day} must provide complete QA-clear NDVI on all three test fields")
        cloud, shadow = cloud_footprint(landsat[donor], qa[donor])
        hidden = cloud | shadow
        masked = np.where(hidden[None], np.nan, original)
        partial_images, partial_origins, diagnostic = partial.run(day, masked)
        partial_values = {name: ndvi_preserving_observed(partial_images[name], masked)[0] for name in PREDICTORS}
        retained = ~hidden & np.isfinite(truth)
        for values in partial_values.values():
            np.testing.assert_array_equal(values[retained], truth[retained])

        dummy = np.full_like(original, np.nan)
        blank_images, blank_origins, blank_diagnostic = blank.run(day, dummy)
        for name in ("global", "adaptive"):
            np.testing.assert_array_equal(blank_images[name], blank_images["temporal"])
        whole = {name: ndvi(blank_images[name])[0] for name in ("temporal", "ridge", "boosting")}
        fused, origin = fusion.predict(day, observed=False, fallback=True)
        fused_controls = {name: value[0] for name, value in fusion.holdout(day).items()}
        np.testing.assert_allclose(fused[origin == 2], fused_controls["fusion"][origin == 2])
        whole["stair_with_fallback"] = fused
        strict = whole | {name: fused_controls[name] for name in MODIS_METHODS}
        eligible = fields & np.isfinite(truth)
        for comparison, values, target in (
            ("partial_cloud", partial_values, eligible & hidden),
            ("missing_acquisition", whole, eligible),
            ("two_pair_fusion", strict, eligible),
        ):
            rows, by_field = score_fields(day, comparison, truth, values, target, masks, output)
            scores.extend(rows)
            for field_id, series in by_field.items():
                for name, array in series.items():
                    samples[comparison][field_id].setdefault(name, []).append(array)

        export_case(output, day, {
            "original_reflectance": original, "partial_input_reflectance": masked, "blank_input_reflectance": dummy,
            "original_ndvi": truth, "partial_input_ndvi": ndvi(masked)[0],
            "transplanted_qa": cloud.astype(np.uint8) + 2 * shadow.astype(np.uint8),
            "modis_ndvi": fused_controls["modis_only"], "stair_origin": origin,
            **{f"partial_{name}_ndvi": values for name, values in partial_values.items()},
            **{f"blank_{name}_ndvi": values for name, values in strict.items() if name != "modis_only"},
            **{f"partial_{name}_origin": flags for name, flags in partial_origins.items()},
            **{f"blank_{name}_origin": flags for name, flags in blank_origins.items()},
        })
        for field_id, field in masks.items():
            gap = field & hidden
            support.append({
                "date": day, "mask_donor": donor, "field": field_id,
                "field_pixels": int(field.sum()), "cloud_hidden": int((field & cloud).sum()),
                "shadow_hidden": int((field & shadow).sum()), "retained_original": int((field & ~hidden).sum()),
                "partial_ridge_nominal": int(((partial_origins["ridge"] == 2) & gap).sum()),
                "partial_boosting_nominal": int(((partial_origins["boosting"] == 2) & gap).sum()),
                "blank_ridge_nominal": int(((blank_origins["ridge"] == 2) & field).sum()),
                "blank_boosting_nominal": int(((blank_origins["boosting"] == 2) & field).sum()),
                "target_modis_clear_pixels": int((np.isfinite(fused_controls["modis_only"]) & field).sum()),
                "two_pair_fusion_pixels": int(((origin == 2) & field).sum()),
                "one_pair_fusion_pixels": int(((origin == 3) & field).sum()),
                "landsat_fallback_pixels": int(((origin == 4) & field).sum()),
                "missing_pixels": int(((origin == 0) & field).sum()),
            })
        cases.append({
            "date": day, "mask_donor": donor, "partial_reference_date": diagnostic["reference_date"],
            "partial_spatial_fell_back_to_temporal": bool(diagnostic["spatial"].get("fallback")),
            "blank_reference_date": blank_diagnostic["reference_date"],
            "temporal_anchor_candidates": diagnostic["temporal_dates"],
        })
        print(f"{day} scored · cloud mask from {donor}", flush=True)

    write_csv(output / "field_date_scores.csv", scores)
    write_csv(output / "summary.csv", summarize(scores))
    write_csv(output / "pixel_support.csv", support)
    for comparison, title, methods in (
        ("partial_cloud", "NDVI inside transplanted cloud and shadow", ("temporal", "adaptive", "ridge", "boosting")),
        ("missing_acquisition", "NDVI when the entire Landsat acquisition is withheld", BLANK_METHODS),
        ("two_pair_fusion", "Does same-day MODIS improve NDVI given the same Landsat anchors?",
         ("same_pairs_landsat", "fusion")),
    ):
        draw_densities(output, masks, samples[comparison], comparison, title, methods)
    blank_files = sorted((output / "blank_models").iterdir())
    (output / "run.json").write_text(json.dumps({
        "cases": cases, "grid": manifest["grid"], "modis_product": manifest["modis_product"],
        "sklearn_version": sklearn.__version__,
        "old_benchmark_dates": PRIOR_TESTS, "fusion_pair_dates": fusion.pair_days,
        "landsat_prediction_source_dates": sorted(anchors),
        "selection": "Fresh dates from spring to fall with complete clear NDVI on all three fields, "
        "varying same-day MODIS support, and QA donors with useful field overlap. Error-independent selection.",
        "training": {
            "partial_gap_acquisitions": len(partial_ridge.training_dates),
            "blank_acquisitions": len(blank_ridge.training_dates),
            "partial_gap_dates": partial_ridge.training_dates,
            "blank_dates": blank_ridge.training_dates,
            "partial_gap_checkpoint_sha256": {name: sha(path) for name, path in model_paths.items()},
            "blank_checkpoint_sha256": {path.name: sha(path) for path in blank_files},
            "historical_input_sha256": {str(year): sha(args.cache / f"clayton_{year}.npz") for year in range(2005, 2025)},
        },
        "input_sha256": {path.name: sha(path) for path in (cache, args.qa, args.fields, args.models / "run.json")},
        "comparison_methods": COMPARISONS, "density_bandwidths": BANDWIDTHS,
        "notes": [
            "QA mask donors supply cloud and shadow geometry only. Their reflectance is never scoring truth.",
            "Landsat temporal interpolation requires anchors before and after, each at most 32 days away.",
            "STAIR strict fusion uses a matched clear Landsat–MODIS pair on each side and target-day MODIS.",
            "Operational STAIR can use one recent matched residual pair or fall back to Landsat interpolation.",
            "All paired metrics use the same scored cells within each comparison.",
        ],
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--qa", type=Path, default=QA)
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    parser.add_argument("--fields", type=Path, default=DEFAULT_FIELDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    target = args.output.resolve()
    if target.exists():
        parser.error(f"Output exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp, threadpool_limits(limits=args.workers):
        staging = Path(temp) / target.name
        staging.mkdir()
        evaluate(args, staging)
        staging.rename(target)
    print(target)


if __name__ == "__main__":
    main()
