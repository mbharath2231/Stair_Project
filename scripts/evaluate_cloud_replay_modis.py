#!/usr/bin/env python3
"""Test Landsat NDVI under replayed QA footprints and calibrate a MODIS correction."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import Restorer, read_fields, save_image, sha
from scripts.collect_ndvi_inputs import SPRING_FALL_CACHE
from scripts.evaluate_landsat_blend import DEFAULT_OUTPUT as BLEND_OUTPUT
from scripts.export_ndvi_timeseries import write_csv
from scripts.review_cloud_mask_holdout import read_band
from scripts.run_acquisition_holdout import FULL_GRID, train
from scripts.run_annual_acquisition_holdout import EXACT_THREE_OUTPUT, MODERATE_OUTPUT
from scripts.run_daily_ndvi import read_cache
from stair.ndvi import DailyNDVI, ndvi

TRAIN_YEARS = tuple(range(2005, 2021))
DEVELOPMENT_YEARS = (2021, 2022, 2023)
TEST_YEARS = (2024, 2025, 2026)
PERIOD_ENDS = ((3, 4, 3, 31), (5, 6, 5, 31), (7, 8, 7, 31), (9, 10, 9, 30))
DONOR_FRACTIONS = (.25, .50, .75)
DEFAULT_OUTPUT = MODERATE_OUTPUT.with_name("clayton_cloud_replay_modis")
METHODS = {
    "temporal": "Temporal interpolation",
    "ridge": "Linear ridge",
    "boosting": "Neighborhood boosting",
    "blend": "Current ridge and boosting blend",
    "modis": "Blend with calibrated MODIS",
}
SUPPORT = {
    0: ("Outside scored fields or replay masks", "#e2e7eb"),
    1: ("Matched field pixel with MODIS support", "#367d87"),
    2: ("Matched field pixel using Landsat fallback", "#9bb9b6"),
    3: ("Missing a Landsat prediction", "#c9444e"),
}


@dataclass
class Replay:
    day: str
    truth: np.ndarray
    values: dict
    innovation: np.ndarray
    direct_adjustment: np.ndarray
    temporal_dates: list
    reference_date: str | None
    pair_dates: list


def archived_split():
    excluded = {"2024-03-13", "2024-04-14", "2025-04-24", "2025-06-28", "2025-08-07", "2025-10-01"}
    for folder in (EXACT_THREE_OUTPUT, MODERATE_OUTPUT):
        excluded.update(json.loads((folder / "run.json").read_text())["test_dates"])
    for name in ("clayton_blank_boosting_tuning", "clayton_2005_2026_moderate_cloud_holdout_tuned"):
        report = json.loads((MODERATE_OUTPUT.parent / name / "development.json").read_text())
        for fold in report["folds"]:
            excluded.update(fold["dates"])
    calibration = json.loads((BLEND_OUTPUT / "calibration.json").read_text())
    for fold in calibration["development_folds"].values():
        excluded.update(fold["development_dates"])
    return excluded


def select_donors(fields, field_union):
    source = json.loads((MODERATE_OUTPUT / "run.json").read_text())
    masks, details = {}, {}
    for case in source["cases"]:
        day = case["date"]
        if int(day[:4]) not in TRAIN_YEARS or case["cloud_class"] != "moderate":
            continue
        mask = read_band(MODERATE_OUTPUT / "dates" / day / "withheld_cloud_shadow.tif")
        covered = mask > 0
        if any(np.count_nonzero(covered & f) < 10 for f in fields.values()):
            continue
        masks[day] = mask
        details[day] = {"source_date": day, "chip_cloud_shadow_fraction": float(covered.mean()),
                        "field_cloud_shadow_fraction": float(covered[field_union].mean())}
    donors = {}
    for fraction in DONOR_FRACTIONS:
        day = min(masks.keys() - donors.keys(),
                  key=lambda key: (abs(details[key]["field_cloud_shadow_fraction"] - fraction), key))
        donors[day] = masks[day]
    return donors, [details[day] for day in donors]


def select_targets(landsat, fields, year, excluded):
    """Choose one fully observed date per two-month bin using only QA and calendar."""
    choices = []
    for day, bands in landsat.items():
        calendar = date.fromisoformat(day)
        if day in excluded or not 3 <= calendar.month <= 10:
            continue
        clear = np.isfinite(ndvi(bands)[0])
        if clear[fields].all() and clear.mean() >= .85:
            choices.append((calendar, float(clear.mean())))
    selected = []
    for first, last, center_month, center_day in PERIOD_ENDS:
        center = date(year, center_month, center_day)
        available = [(abs((day - center).days), -coverage, day) for day, coverage in choices
                     if first <= day.month <= last]
        if available:
            selected.append(min(available)[2].isoformat())
    return selected


def reconstruct(cache, years, excluded, fields, ridge, boosting, blend_weights):
    for year in years:
        _, landsat, modis = read_cache(cache / f"clayton_{year}.npz", year)
        withheld = set(select_targets(landsat, fields, year, excluded))
        permitted = {day: image for day, image in landsat.items() if day not in withheld}
        restorer = Restorer(permitted, ridge, boosting)
        fusion = DailyNDVI(permitted, modis)
        if withheld.intersection(fusion.pair_days):
            raise RuntimeError("A withheld Landsat target became a fusion anchor")
        for day in sorted(withheld):
            truth = ndvi(landsat[day])[0]
            reconstruction, _, audit = restorer.run(day, np.full_like(landsat[day], np.nan))
            if withheld.intersection(audit["temporal_dates"]) or audit["reference_date"] in withheld:
                raise RuntimeError(f"Withheld Landsat entered the reconstruction of {day}")
            values = {name: ndvi(reconstruction[name])[0] for name in ("temporal", "ridge", "boosting")}
            values["blend"] = sum(blend_weights[name] * values[name] for name in ("ridge", "boosting"))
            candidate = fusion.holdout(day)
            fused = candidate["fusion"][0]
            innovation = fused - candidate["same_pairs_landsat"][0]
            direct = fused - values["blend"]
            target = date.fromisoformat(day)
            yield Replay(day, truth, values, innovation, direct, audit["temporal_dates"],
                         audit["reference_date"], [anchor for anchor in fusion.pair_days
                                                   if abs((date.fromisoformat(anchor) - target).days) <= 32])


def common_pixels(case, fields, footprint):
    return (fields & footprint & np.isfinite(case.truth) &
            np.logical_and.reduce([np.isfinite(values) for values in case.values.values()]))


def modis_adjustment(case, variant):
    if variant == "matched-anchor innovation":
        return case.innovation
    return case.direct_adjustment


def add_adjustment(baseline, adjustment, weight):
    """Use the Landsat blend wherever the MODIS adjustment is unavailable."""
    return np.clip(baseline + weight * np.where(np.isfinite(adjustment), adjustment, 0), -1., 1.)


def calibrate(cases, fields, footprint):
    results = []
    for variant in ("matched-anchor innovation", "direct fusion blend"):
        samples = []
        for case in cases:
            common = common_pixels(case, fields, footprint)
            if common.any():
                adjustment = modis_adjustment(case, variant)[common]
                samples.append((case.values["blend"][common], case.truth[common], adjustment))
        if not samples:
            raise ValueError("Development has no comparable pixels")
        # Lock one coefficient in [0, 1], equally weighting each acquisition.
        for weight in np.linspace(0., 1., 21):
            losses = [np.mean((add_adjustment(base, signal, weight) - truth) ** 2)
                      for base, truth, signal in samples]
            results.append({"variant": variant, "weight": float(weight), "mean_date_mse": float(np.mean(losses))})
    return min(results, key=lambda row: (row["mean_date_mse"], row["weight"])), results


def scores(truth, prediction, mask):
    errors = prediction[mask].astype(np.float64) - truth[mask]
    if not len(errors):
        return {"rmse": None, "mae": None, "bias": None}
    return {"rmse": float(np.sqrt(np.mean(errors**2))), "mae": float(np.abs(errors).mean()),
            "bias": float(errors.mean())}


def draw_case(path, day, truth, values, qa, fields, scores):
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 5, figsize=(15, 4.4))
    fig.subplots_adjust(left=.015, right=.985, top=.77, bottom=.22, wspace=.08)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#e2e7eb")
    fig.suptitle(f"Clayton | Withheld clear Landsat {day} | Replayed cloud and shadow footprints",
                 fontsize=15, fontweight="bold", y=.965)
    footprint = qa > 0
    for axis, title, raster in zip(axes[:4], ("Observed Landsat", "Observed inside replay footprint",
                                            "Ridge and boosting blend", "Blend with MODIS"),
                                   (truth, np.where(footprint, truth, np.nan), values["blend"], values["modis"])):
        key = {"Ridge and boosting blend": "blend", "Blend with MODIS": "modis"}.get(title)
        axis.set_title(title + (f"\nRMSE {scores[key]:.5f}" if key and scores[key] is not None else ""), fontsize=10)
        rendered = axis.imshow(raster, cmap=cmap, vmin=-.2, vmax=1, interpolation="nearest")
    mask_colors = ("#e2e7eb", "#f2b452", "#906ab9")
    axes[-1].imshow(qa, cmap=ListedColormap(mask_colors), vmin=-.5, vmax=2.5, interpolation="nearest")
    axes[-1].set_title("Union of three actual QA footprints", fontsize=10)
    axes[-1].legend(handles=[Patch(color=c, label=l) for c, l in zip(mask_colors[1:], ("Cloud", "Shadow"))],
                    loc="upper center", bbox_to_anchor=(.5, 0), frameon=False)
    for axis in axes:
        axis.contour(fields, levels=[.5], colors="#fff9a4", linewidths=.55)
        axis.set_axis_off()
    scale = fig.add_axes([.19, .14, .48, .035])
    fig.colorbar(rendered, cax=scale, orientation="horizontal", label="NDVI")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_case(output, case, fields, qa, donors, calibration):
    footprint = qa > 0
    common = common_pixels(case, fields, footprint)
    signal = modis_adjustment(case, calibration["variant"])
    available = common & np.isfinite(signal)
    values = {**case.values, "modis": add_adjustment(case.values["blend"], signal, calibration["weight"])}
    truth_counts = np.count_nonzero(fields & footprint & np.isfinite(case.truth))
    rows = []
    for name, scored in [("union", common), *((day, common & (mask > 0)) for day, mask in donors.items())]:
        row = {"date": case.day, "footprint": name, "scored_pixels": int(scored.sum()),
               "modis_supported_pixels": int((scored & available).sum())}
        for key, prediction in values.items():
            row.update({f"{key}_{metric}": value for metric, value in scores(case.truth, prediction, scored).items()})
        for key in ("blend", "modis"):
            row[f"{key}_on_modis_support_rmse"] = scores(case.truth, values[key], scored & available)["rmse"]
        rows.append(row)
    rows[0]["observed_pixels_in_union"] = int(truth_counts)
    folder = output / "dates" / case.day
    status = np.where(fields & footprint & np.isfinite(case.truth), 3, 0)
    status[common] = 2
    status[available] = 1
    display = footprint & np.isfinite(case.truth) & np.logical_and.reduce(
        [np.isfinite(value) for value in case.values.values()])
    masked = {key: np.where(display, value, np.nan) for key, value in values.items()}
    tiles = {"original_NDVI": case.truth, "paired_original_NDVI": np.where(display, case.truth, np.nan),
             "score_mask": common, "withheld_cloud_shadow": qa, "comparison_support": status,
             **{f"{key}_NDVI": value for key, value in masked.items()}}
    for name, image in tiles.items():
        save_image(folder / f"{name}.tif", image, FULL_GRID, [name], date=case.day)
    draw_case(folder / "comparison.png", case.day, case.truth, masked, qa, fields,
              {key: rows[0][f"{key}_rmse"] for key in METHODS})
    return rows[0], rows[1:]


def plot_validation(output, rows):
    from matplotlib import pyplot as plt

    positions = np.arange(len(rows))
    blend = np.array([row["blend_rmse"] for row in rows], dtype=float)
    modis = np.array([row["modis_rmse"] for row in rows], dtype=float)
    available = np.array([row["modis_supported_pixels"] for row in rows])
    count = np.array([row["scored_pixels"] for row in rows])
    change = blend - modis
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, layout="constrained")
    fig.suptitle("Clayton cloud-mask replay | Individual acquisition scores", fontweight="bold")
    for index, before, after in zip(positions, blend, modis):
        axes[0].plot([index, index], [before, after], color="#a6b2bf", linewidth=1)
    axes[0].scatter(positions - .06, blend, color="#4b5b72", marker="o", label="Current blend")
    axes[0].scatter(positions + .06, modis, color="#167a70", marker="D", label="Blend with MODIS")
    axes[0].set_ylabel("NDVI RMSE")
    axes[0].legend(frameon=False)
    axes[1].axhline(0, linewidth=1, color="#687481")
    axes[1].bar(positions, change, width=.58, color=np.where(change >= 0, "#167a70", "#ae5c39"))
    for i, fraction in enumerate(np.divide(available, count, out=np.zeros(len(rows)), where=count > 0)):
        axes[1].annotate(f"{fraction:.0%}", (i, 0), xytext=(0, 4 if change[i] <= 0 else -13),
                         textcoords="offset points", ha="center", fontsize=8)
    axes[1].set_title("Positive bars favor MODIS. Labels show MODIS support among scored pixels.", loc="left", fontsize=10)
    axes[1].set_ylabel("Current − MODIS RMSE")
    axes[1].set_xticks(positions, [row["date"] for row in rows], rotation=36, ha="right")
    for axis in axes:
        axis.grid(axis="y", alpha=.21)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "rmse_by_date.png", dpi=165)
    plt.close(fig)


def summarize_validation(rows):
    scored = [row for row in rows if row["blend_rmse"] is not None]
    changes = np.array([row["blend_rmse"] - row["modis_rmse"] for row in scored])
    if not len(changes):
        raise ValueError("Test acquisitions have no comparable field pixels")
    best = int(np.argmax(changes))
    return {
        "scored_dates": len(scored),
        "scored_pixels": sum(row["scored_pixels"] for row in scored),
        "modis_supported_pixels": sum(row["modis_supported_pixels"] for row in scored),
        "modis_win_dates": int(np.sum(changes > 1e-7)),
        "modis_loss_dates": int(np.sum(changes < -1e-7)),
        "tie_dates": int(np.sum(np.abs(changes) <= 1e-7)),
        "mean_acquisition_scores": {
            key: {metric: float(np.mean([row[f"{key}_{metric}"] for row in scored]))
                  for metric in ("rmse", "mae", "bias")} for key in METHODS
        },
        "mean_rmse_reduction_vs_blend": float(np.mean(changes)),
        "largest_rmse_reduction_date": scored[best]["date"],
        "mean_rmse_reduction_excluding_best_date": (float(np.mean(np.delete(changes, best)))
                                                  if len(changes) > 1 else None),
    }


def run(cache, output, workers):
    prior = json.loads((BLEND_OUTPUT / "run.json").read_text())
    weights = prior["hybrid_calibration"]
    fields_file = MODERATE_OUTPUT / "fields.gpkg"
    _, masks = read_fields(fields_file)
    fields = np.logical_or.reduce(tuple(masks.values()))
    excluded = archived_split()
    donors, details = select_donors(masks, fields)
    qa = np.where(np.logical_or.reduce([a == 1 for a in donors.values()]), 1,
                  2 * np.logical_or.reduce([a == 2 for a in donors.values()]))
    footprint = qa > 0
    for day, mask in donors.items():
        save_image(output / "donors" / f"{day}.tif", mask, FULL_GRID, ["Original Landsat QA cloud and shadow"])
    shutil.copy2(fields_file, output / "fields.gpkg")
    ridge, boosting, history = train(cache, set(), workers, years=TRAIN_YEARS, blank_target=True)
    development = list(reconstruct(cache, DEVELOPMENT_YEARS, excluded, fields, ridge, boosting, weights))
    calibration, grid = calibrate(development, fields, footprint)
    write_csv(output / "development_calibration.csv", grid)
    print(f"Locked on {len(development)} development acquisitions: {calibration}", flush=True)
    results, by_footprint, cases = [], [], []
    held_out = list(reconstruct(cache, TEST_YEARS, excluded, fields, ridge, boosting, weights))
    for case in held_out:
        row, rows = score_case(output, case, fields, qa, donors, calibration)
        results.append(row)
        by_footprint.extend(rows)
        cases.append({"date": case.day, "temporal_dates": case.temporal_dates, "reference_date": case.reference_date,
                      "modis_pair_dates": case.pair_dates, "cloud_shadow_fraction": float(footprint.mean())})
        print(f"{case.day}: {row['scored_pixels']} replayed field pixels, {row['modis_supported_pixels']} MODIS-supported", flush=True)
    write_csv(output / "rmse_by_date.csv", results)
    write_csv(output / "rmse_by_footprint.csv", by_footprint)
    plot_validation(output, results)
    report = {
        "comparison_type": "cloud footprint replay",
        "methods": METHODS, "support_classes": SUPPORT, "cases": cases, "donors": details,
        "training_years": list(TRAIN_YEARS), "training_dates": list(ridge.training_dates),
        "training_pixel_dates": ridge.training_pixel_dates, "training_audit": history,
        "development_years": list(DEVELOPMENT_YEARS), "development_dates": [case.day for case in development],
        "test_years": list(TEST_YEARS), "prior_benchmark_dates_excluded_from_selection": sorted(excluded),
        "base_blend_weights": weights,
        "base_blend_manifest_sha256": sha(BLEND_OUTPUT / "run.json"),
        "selected_calibration": calibration,
        "test_summary": summarize_validation(results),
        "target_rule": "Use QA-clear fields and at least 85% clear chip NDVI. Choose the closest date to the center of each two-month period.",
        "holdout": "Every target Landsat acquisition is removed from all temporal and fusion predictor inputs. "
                   "Three measured historical masks are transferred only for scoring. Union counts a pixel once per acquisition.",
    }
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a new output directory and a positive worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".cloud_replay_") as temp:
        work = Path(temp) / args.output.name
        work.mkdir()
        with threadpool_limits(limits=args.workers):
            run(args.cache, work, args.workers)
        work.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
