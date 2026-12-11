#!/usr/bin/env python3
"""Recover missing predictions on the fixed annual Landsat holdout split."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import read_fields, save_image, sha
from scripts.collect_ndvi_inputs import SPRING_FALL_CACHE
from scripts.export_ndvi_timeseries import write_csv
from scripts.review_cloud_mask_holdout import read_band, score
from scripts.run_acquisition_holdout import FULL_GRID, read_landsat
from scripts.run_clear_chip_holdout import DEFAULT_OUTPUT as BASELINE, METHODS, SUPPORT, draw_comparison
from scripts.tune_blank_boosting import fingerprint
from stair.ndvi import ndvi
from stair.temporal import interpolate_temporal_numpy

DEFAULT_OUTPUT = BASELINE.with_name("clayton_2005_2026_completed_holdout")
CAUSES = {
    0: ("Original estimates available", "#e2e7eb"),
    1: ("No valid Landsat before target within 32 days", "#3884a6"),
    2: ("No valid Landsat after target within 32 days", "#d37d34"),
    3: ("No valid Landsat on either side within 32 days", "#8868a9"),
    4: ("Two-sided reflectance produced invalid NDVI", "#c9444e"),
}
SOURCES = {
    0: ("Original estimates retained", "#e2e7eb"),
    1: ("Physically valid pair within 32 days", "#498170"),
    2: ("Two-sided interpolation within 64 days", "#227b91"),
    3: ("One-sided Landsat within 32 days", "#b59251"),
    4: ("One-sided Landsat within 64 days", "#c26c34"),
    5: ("Closest valid same-season Landsat beyond 64 days", "#8a66ab"),
    6: ("Unresolved", "#c9444e"),
}


def gap_causes(values, dates, day, missing):
    original = interpolate_temporal_numpy(values, dates, day)
    before = np.isfinite(original.before_age_days).all(axis=0)
    after = np.isfinite(original.after_age_days).all(axis=0)
    return np.where(missing, np.select([~before & after, before & ~after, ~before & ~after], [1, 2, 3], 4), 0)


def recover(values, dates, day, missing):
    """Use physically valid Landsat spectra and keep the source of each recovered estimate."""
    valid = np.broadcast_to(
        (np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1) & (values.sum(axis=1) > 0))[:, None],
        values.shape,
    )
    estimates = np.full(missing.shape, np.nan)
    ages = np.full(missing.shape, np.nan)
    source = np.where(missing, 6, 0).astype(np.uint8)

    def use(prediction, allowed, age, code):
        use_here = (source == 6) & allowed & np.isfinite(prediction)
        estimates[use_here] = prediction[use_here]
        ages[use_here] = age[use_here]
        source[use_here] = code

    for window, paired_code, single_code in ((32, 1, 3), (64, 2, 4)):
        bracket = interpolate_temporal_numpy(values, dates, day, valid_mask=valid, max_distance_days=window,
                                             allow_one_sided=True)
        candidate = ndvi(bracket.prediction)[0]
        age = np.fmax(bracket.before_age_days[0], bracket.after_age_days[0])
        use(candidate, bracket.status[0] == 1, age, paired_code)
        if window == 32:
            short = candidate, bracket.status[0], age, single_code
        else:
            use(short[0], short[1] >= 2, short[2], short[3])
            use(candidate, bracket.status[0] >= 2, age, single_code)

    target = date.fromisoformat(day)
    offsets = [abs((date.fromisoformat(observed) - target).days) for observed in dates]
    for index in sorted(range(len(dates)), key=offsets.__getitem__):
        if not np.any(source == 6):
            break
        if not offsets[index]:
            continue
        selected = (source == 6) & valid[index, 0]
        if selected.any():
            estimates[selected] = ndvi(values[index])[0][selected]
            ages[selected] = offsets[index]
            source[selected] = 5
    return estimates.astype(np.float32), source, ages


def draw_recovery(path, day, before, after, source, fields, n):
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    fig.subplots_adjust(left=.026, right=.975, top=.78, bottom=.25, wspace=.16)
    fig.suptitle(f"Clayton | Recovered Landsat NDVI pixels | {day}", y=.96, fontsize=16, fontweight="bold")
    fig.text(.5, .86, f"{n:,} additional pixels with estimates from all four methods", ha="center", fontsize=11)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#e2e7eb")
    for axis, values, title in zip(axes[:2], (before, after), ("Boosting before recovery", "Boosting with gap recovery")):
        rendered = axis.imshow(values, cmap=cmap, vmin=-.2, vmax=1, interpolation="nearest")
        axis.set_title(title, fontsize=10)
    axes[2].imshow(source, cmap=ListedColormap([color for _, color in SOURCES.values()]),
                   vmin=-.5, vmax=6.5, interpolation="nearest")
    axes[2].set_title("Source of recovered pixels", fontsize=10)
    axes[2].legend(handles=[Patch(color=SOURCES[k][1], label=SOURCES[k][0]) for k in np.unique(source)],
                   loc="upper center", bbox_to_anchor=(.5, 0), fontsize=7, frameon=False)
    for axis in axes:
        axis.contour(fields, levels=[.5], colors="#fff9a4", linewidths=.55)
        axis.set_axis_off()
    scale = fig.add_axes([.11, .155, .46, .033])
    fig.colorbar(rendered, cax=scale, orientation="horizontal", label="NDVI")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare_date(baseline, output, day, values, dates, fields):
    previous = baseline / "dates" / day
    folder = output / "dates" / day
    observed = read_band(previous / "original_NDVI.tif")
    original = {key: read_band(previous / f"{key}_NDVI.tif") for key in METHODS}
    support = np.isfinite(observed)
    present = np.logical_and.reduce([np.isfinite(image) for image in original.values()])
    missing = ~present
    diagnostic = np.zeros_like(present, dtype=np.uint8)
    origin = diagnostic.copy()
    ages = np.full(observed.shape, np.nan)
    completed = original
    if missing.any():
        diagnostic = gap_causes(values, dates, day, missing)
        fallback, origin, ages = recover(values, dates, day, missing)
        completed = {key: np.where(np.isfinite(image), image, fallback) for key, image in original.items()}
    matched_before = support & present
    np.testing.assert_array_equal(matched_before, read_band(previous / "score_mask.tif") == 1)
    full_after = np.logical_and.reduce([np.isfinite(image) for image in completed.values()])
    matched_after = support & full_after
    gained = ~matched_before & matched_after
    coverage = {"date": day, "chip_pixels": observed.size, "observed_pixels": int(support.sum()),
                "before_prediction_pixels": int(present.sum()), "after_prediction_pixels": int(full_after.sum()),
                "full_reference": bool(support.all()), "full_reconstruction": bool(full_after.all()),
                "matched_before": int(matched_before.sum()), "matched_pixels": int(matched_after.sum()),
                "verified_new_pixels": int(gained.sum()), "max_recovery_age_days": int(np.nanmax(ages)) if np.isfinite(ages).any() else None}
    for key in range(1, 5):
        coverage[f"cause_{key}_pixels"] = int(np.count_nonzero(diagnostic == key))
    for key in range(1, 7):
        coverage[f"source_{key}_pixels"] = int(np.count_nonzero(origin == key))
    row = {"date": day, "old_matched_pixels": int(matched_before.sum()), "new_matched_pixels": int(gained.sum()),
           "completed_matched_pixels": int(matched_after.sum())}
    for key in METHODS:
        prior = original[key]
        recovered = completed[key]
        finite = np.isfinite(prior)
        np.testing.assert_array_equal(prior[finite], recovered[finite])
        row[f"{key}_original_rmse"] = score(observed, prior, matched_before)["rmse"]
        row[f"{key}_completed_rmse"] = score(observed, recovered, matched_after)["rmse"]
        row[f"{key}_recovered_pixels_rmse"] = score(observed, recovered, gained)["rmse"]
    diagnostics = {"original_NDVI": observed, "paired_original_NDVI": np.where(matched_after, observed, np.nan),
                   "score_mask": matched_after, "comparison_support": np.where(matched_after, 1, 2 * support),
                   "gap_cause": diagnostic, "gap_source": origin, "recovery_age_days": ages,
                   "before_boosting_NDVI": original["boosting"],
                   **{f"{key}_NDVI": image for key, image in completed.items()}}
    for key, image in diagnostics.items():
        save_image(folder / f"{key}.tif", image, FULL_GRID, [key], date=day)
    draw_comparison(folder / "comparison.png", day, observed, completed,
                    {key: row[f"{key}_completed_rmse"] for key in METHODS}, fields, coverage)
    if missing.any():
        draw_recovery(folder / "gap_recovery.png", day, original["boosting"], completed["boosting"],
                      origin, fields, coverage["after_prediction_pixels"] - coverage["before_prediction_pixels"])
    return coverage, row


def run(cache, baseline, output):
    manifest = baseline / "run.json"
    report = json.loads(manifest.read_text(encoding="utf-8"))
    if report["comparison_type"] != "clear chip annual holdout":
        raise ValueError("Use the fixed clear-chip annual holdout as the recovery baseline")
    held_out = set(report["test_dates"])
    if len(held_out) != 66 or any(n != 3 for n in Counter(day[:4] for day in held_out).values()):
        raise ValueError("The archive must contain exactly three holdouts per year")
    shutil.copy2(baseline / "fields.gpkg", output / "fields.gpkg")
    fields = np.logical_or.reduce(tuple(read_fields(output / "fields.gpkg")[1].values()))
    coverage, scores = [], []
    for year in report["test_years"]:
        if fingerprint(cache / f"clayton_{year}.npz") != report["training_cache_sha256"][str(year)]:
            raise ValueError(f"Landsat cache differs from the fixed holdout for {year}")
        retained = {day: image for day, image in read_landsat(cache, year).items() if day not in held_out}
        dates = sorted(retained)
        values = np.stack([retained[day] for day in dates])
        for day in sorted(target for target in held_out if target[:4] == str(year)):
            cov, result = compare_date(baseline, output, day, values, dates, fields)
            coverage.append(cov)
            scores.append(result)
        print(f"{year}: recovered missing predictions across the three fixed dates", flush=True)
    write_csv(output / "coverage_by_date.csv", coverage)
    write_csv(output / "rmse_by_date.csv", scores)
    summary = {
        "fully_predicted_before": sum(row["before_prediction_pixels"] == row["chip_pixels"] for row in coverage),
        "fully_predicted_after": sum(row["full_reconstruction"] for row in coverage),
        "fully_observed_references": sum(row["full_reference"] for row in coverage),
        "new_observed_pixel_dates": sum(row["verified_new_pixels"] for row in coverage),
        "gap_causes": {k: sum(row[f"cause_{k}_pixels"] for row in coverage) for k in range(1, 5)},
        "recovery_sources": {k: sum(row[f"source_{k}_pixels"] for row in coverage) for k in range(1, 7)},
    }
    result = {"comparison_type": "gap recovery clear chip", "test_years": report["test_years"],
              "test_dates": sorted(held_out), "methods": METHODS, "support_classes": SUPPORT,
              "gap_causes": CAUSES, "gap_sources": SOURCES, "cases": coverage, "summary": summary,
              "baseline_manifest_sha256": sha(manifest),
              "scoring": "Archive original scores, completed scores on common observed support, and scores on newly "
                         "verified pixels as separate columns. Preserve all original finite prediction values."}
    (output / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".recover_chip_") as temp:
        work = Path(temp) / args.output.name
        work.mkdir()
        run(args.cache, args.baseline, work)
        work.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
