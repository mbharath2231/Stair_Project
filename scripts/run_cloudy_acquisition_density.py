#!/usr/bin/env python3
"""Compare cloudy-date Landsat and matched NDVI estimates using probability densities."""
from __future__ import annotations

import argparse
from datetime import date
from itertools import combinations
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
from scripts.analyse_field_timeseries import COLORS, Restorer, read_fields, save_image
from scripts.collect_cloud_holdout_qa import QA_CACHE
from scripts.collect_ndvi_inputs import GRID, SPRING_FALL_CACHE
from scripts.export_ndvi_timeseries import write_csv
from scripts.run_acquisition_holdout import DEFAULT_FIELDS, DEFAULT_MODEL_MANIFEST, FULL_GRID, WINDOW, train
from scripts.run_annual_acquisition_holdout import YEARS, bits
from scripts.run_daily_ndvi import read_cache
from stair.holdout_density import gaussian_density, matched_samples
from stair.landsat_harmonization import scene_sources
from stair.ndvi import ndvi

DEFAULT_OUTPUT = ROOT / "outputs/field_validation/clayton_2005_2026_cloudy_density"
LABELS = {"original": "Original Landsat", "ridge": "Ridge regression", "boosting": "Neighborhood boosting"}
METHODS = ("ridge", "boosting")
NDVI_BANDWIDTH = .04
ERROR_BANDWIDTH = .025


def load_qa(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(zip(saved["dates"].tolist(), saved["flags"], strict=True))


def cloud_footprint(observed_reflectance, flags):
    """Classify cloud flags only where the same-date reflectance mosaic is missing."""
    missing = ~np.isfinite(observed_reflectance).all(axis=0)
    cloud = missing & flags[0]
    shadow = missing & flags[1] & ~cloud
    return cloud, shadow


def choose_cases(images, masks, flags, original_training, *, cloud_band=None, candidate_audit=None):
    fields = np.logical_or.reduce(tuple(masks.values()))
    per_field = {fid: bits(mask[fields]) for fid, mask in masks.items()}
    dates = {key: date.fromisoformat(key) for key in images}
    valid = {key: np.isfinite(image).all(axis=0) for key, image in images.items()}
    valid_bits = {key: bits(mask[fields]) for key, mask in valid.items()}
    clear_chip = {key: mask.mean() for key, mask in valid.items()}
    candidates, truth_bits = {}, {}
    for day, qa in sorted(flags.items()):
        cloud, shadow = cloud_footprint(images[day], qa)
        # A study-grid cloud is required. Prefer dates where an actual field is affected.
        cloud_total = int((cloud | shadow).sum())
        if cloud_total == 0:
            continue
        observed = np.isfinite(ndvi(images[day])[0])
        field_counts = {fid: int(observed[mask].sum()) for fid, mask in masks.items()}
        if not all(field_counts.values()):
            continue
        cloud_counts = {fid: int((cloud & mask).sum()) for fid, mask in masks.items()}
        shadow_counts = {fid: int((shadow & mask).sum()) for fid, mask in masks.items()}
        offsets = {key: (value - dates[day]).days for key, value in dates.items()}
        candidates[day] = {
            "date": day, "original_training_target": day in original_training,
            "original_valid_pixels": field_counts, "cloud_pixels": cloud_counts, "shadow_pixels": shadow_counts,
            "chip_cloud_pixels": int(cloud.sum()), "chip_shadow_pixels": int(shadow.sum()),
        }
        if cloud_band is not None:
            fraction = cloud_total / cloud.size
            low, high = cloud_band
            category = "lighter" if fraction < low else "heavier" if fraction > high else "moderate"
            candidates[day].update(cloud_shadow_fraction=fraction, cloud_class=category)
        truth_bits[day] = (
            bits(observed[fields]),
            [k for k, offset in offsets.items() if -WINDOW <= offset < 0],
            [k for k, offset in offsets.items() if 0 < offset <= WINDOW],
            sorted((abs(o), o > 0, k) for k, o in offsets.items()
                   if 0 < abs(o) <= 21 and clear_chip[k] >= .95),
        )
    if not candidates:
        raise ValueError(f"No confirmed cloudy date with valid field observations in {next(iter(dates.values())).year}")

    def evaluate(chosen):
        withheld = set(chosen)
        cases = []
        minimum = 1.
        references = 0
        for day in chosen:
            truth, before, after, possible_refs = truth_bits[day]
            both = truth
            for neighbors in (before, after):
                support = 0
                for key in neighbors:
                    if key not in withheld:
                        support |= valid_bits[key]
                both &= support
            case = candidates[day].copy()
            cover = {fid: (both & mask).bit_count() for fid, mask in per_field.items()}
            case["two_sided_observed_pixels"] = cover
            case["expected_reference_date"] = next((k for _, _, k in possible_refs if k not in withheld), None)
            references += case["expected_reference_date"] is not None
            minimum = min(minimum, *(cover[fid] / case["original_valid_pixels"][fid] for fid in masks))
            cases.append(case)
        field_cloudy = sum(any(c["cloud_pixels"].values()) or any(c["shadow_pixels"].values()) for c in cases)
        affected_fields = sum(sum(c["cloud_pixels"][f] + c["shadow_pixels"][f] > 0 for f in masks) for c in cases)
        training = sum(c["original_training_target"] for c in cases)
        n = len(cases)
        if cloud_band is not None:
            outside = sum(max(low - c["cloud_shadow_fraction"], c["cloud_shadow_fraction"] - high, 0)
                          for c in cases)
            moderate = sum(c["cloud_class"] == "moderate" for c in cases)
            return (moderate, minimum >= .5, -outside, references, field_cloudy, training, minimum), cases
        return (minimum >= .5, n, field_cloudy, references, affected_fields, training, minimum), cases

    if cloud_band is not None:
        if len(candidates) < 3:
            raise ValueError(f"Only {len(candidates)} scorable cloudy acquisitions in {next(iter(dates.values())).year}")
        if candidate_audit is not None:
            candidate_audit.update(cloudy_candidates=len(candidates), moderate_candidates=sum(
                case["cloud_class"] == "moderate" for case in candidates.values()))
        return max((evaluate(days) for days in combinations(candidates, 3)), key=lambda item: item[0])[1]

    # Prefer at least two targets. Retain fallbacks and lower-coverage dates as explicit cases if needed.
    sizes = (2, 3) if len(candidates) >= 2 else (1,)
    return max((evaluate(days) for size in sizes for days in combinations(candidates, size)),
               key=lambda item: item[0])[1]


def score_case(day, folder, truth_image, flags, predicted, origins, masks):
    cloud, shadow = cloud_footprint(truth_image, flags)
    observed = ndvi(truth_image)[0]
    estimates = {method: ndvi(predicted[method])[0] for method in METHODS}
    observation_mask = np.isfinite(observed)
    chip_common = observation_mask & np.logical_and.reduce([np.isfinite(v) for v in estimates.values()])
    field_footprint = np.logical_or.reduce(tuple(masks.values()))
    score_mask = chip_common & field_footprint
    folder.mkdir(parents=True)
    products = {
        "01_original_NDVI": observed, "02_ridge_original_mask": np.where(observation_mask, estimates["ridge"], np.nan),
        "03_boosting_original_mask": np.where(observation_mask, estimates["boosting"], np.nan),
        "04_original_valid_mask": observation_mask, "05_QA_cloud_mask": cloud, "06_QA_shadow_mask": shadow,
        "07_common_field_score_mask": score_mask,
    }
    for name, values in products.items():
        save_image(folder / f"{name}.tif", values.astype("float32"), FULL_GRID, [name], date=day)
    rows, samples = [], {}
    for fid, field in masks.items():
        common, stats = matched_samples(observed[None], {m: a[None] for m, a in estimates.items()}, field, ["NDVI"])
        np.testing.assert_array_equal(common, field & score_mask)
        samples[fid] = {"original": observed[common], **{name: array[common] for name, array in estimates.items()}}
        row = {"year": int(day[:4]), "date": day, "field_id": fid, "field_pixels": int(field.sum()),
               "cloud_pixels": int((field & cloud).sum()), "shadow_pixels": int((field & shadow).sum()),
               "other_invalid_original_pixels": int((field & ~observation_mask & ~cloud & ~shadow).sum()),
               "original_valid_pixels": stats["eligible_pixels"], "matched_pixels": stats["common_pixels"]}
        for name in METHODS:
            scores = stats["methods"].get(name, {}).get("NDVI", {})
            for key in ("rmse", "mae", "bias", "wasserstein"):
                row[f"{name}_{key}"] = scores.get(key)
            row[f"{name}_direct_pixels"] = int((common & (origins[name] == 2)).sum())
        rows.append(row)
    return rows, samples


def annual_score(year, fid, data, rows):
    matching = [r for r in rows if r["field_id"] == fid]
    n = len(data["original"])
    result = {"year": year, "field_id": fid, "dates": len(matching), "matched_pixel_dates": n}
    for key in ("field_pixels", "cloud_pixels", "shadow_pixels", "other_invalid_original_pixels", "original_valid_pixels"):
        result[key + "_summed_over_dates"] = sum(r[key] for r in matching)
    for name in METHODS:
        error = data[name] - data["original"]
        result[f"{name}_rmse"] = float(np.sqrt(np.mean(error ** 2))) if n else None
        result[f"{name}_mae"] = float(np.mean(np.abs(error))) if n else None
        result[f"{name}_bias"] = float(error.mean()) if n else None
        result[f"{name}_wasserstein"] = float(np.mean(np.abs(np.sort(data[name]) - np.sort(data["original"])))) if n else None
        result[f"{name}_direct_pixel_dates"] = sum(r[f"{name}_direct_pixels"] for r in matching)
    return result


def draw_year(path, year, cases, samples, summary, scales):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(samples), 2, figsize=(12.7, 8.7), squeeze=False)
    fig.subplots_adjust(left=.085, right=.97, bottom=.115, top=.78, wspace=.23, hspace=.83)
    fig.text(.085, .96, f"{year}  |  NDVI on matched clear Landsat pixels", fontsize=20,
             fontweight="bold", color="#172435", va="top")
    fig.text(.085, .899, "Cloudy acquisitions withheld from model fitting and prediction inputs", fontsize=11, color="#455267")
    fig.text(.085, .867, "Dates  " + "   /   ".join(c["date"] for c in cases), fontsize=10, color="#455267")
    styles = {"original": "-", "ridge": "--", "boosting": "-."}
    legend = [Line2D([0], [0], color=COLORS[name], lw=1.9, ls=styles[name], label=label)
              for name, label in LABELS.items()]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.078, .855), ncols=3, frameon=False)
    for idx, (fid, data) in enumerate(samples.items()):
        left, right = axes[idx]
        score = summary[idx]
        total = score["matched_pixel_dates"]
        cloud = score["cloud_pixels_summed_over_dates"] + score["shadow_pixels_summed_over_dates"]
        left.set_title(f"{fid}   |   {total:,} matched   |   {cloud:,} cloud or shadow", loc="left", fontsize=10.6, weight="bold")
        if total:
            for ax, series, grid, bandwidth in (
                (left, data, scales[0], NDVI_BANDWIDTH),
                (right, {m: data[m] - data["original"] for m in METHODS}, scales[1], ERROR_BANDWIDTH),
            ):
                for name, values in series.items():
                    ax.plot(grid, gaussian_density(values, grid, bandwidth), color=COLORS[name], ls=styles[name], lw=1.8)
            right.set_title(f"Ridge RMSE {score['ridge_rmse']:.4f}    |    Boosting RMSE {score['boosting_rmse']:.4f}",
                            loc="left", fontsize=10.6, weight="bold")
        else:
            for ax in (left, right):
                ax.text(.5, .5, "No paired pixels", transform=ax.transAxes, ha="center")
        right.axvline(0, color="#708090", lw=1, ls=":")
        for ax, grid in zip((left, right), scales):
            ax.set_xlim(grid[0], grid[-1]); ax.set_ylim(bottom=0)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=9)
            ax.grid(axis="y", color="#e0e6ee", lw=.7)
        left.set_ylabel("Probability density")
        if idx == len(samples) - 1:
            left.set_xlabel("NDVI (fixed bandwidth 0.04)")
            right.set_xlabel("Restored minus original NDVI (fixed bandwidth 0.025)")
    fallback = sum(c["reference_date"] is None for c in cases)
    suffix = f" Both methods use temporal fallback on {fallback} date(s)." if fallback else ""
    fig.text(.085, .027, "Each curve has unit area. Counts are pixel-date pairs. Clouds, shadows and other missing originals are excluded."
             + suffix, fontsize=8.4, color="#455267")
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def run(args, output):
    fields, masks = read_fields(args.fields)
    archived = json.loads(args.model_manifest.read_text())
    originally_trained = set(archived["training"]["twenty_full"]["dates"])
    cases_by_year, lineage = {}, {}
    for year in YEARS:
        path = args.cache / f"clayton_{year}.npz"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if year <= 2024 and digest != archived["input_sha256"][str(year)]:
            raise ValueError(f"Historical archive checksum differs for {year}")
        manifest, images, _ = read_cache(path, year)
        flags = load_qa(args.qa / f"clayton_{year}_qa.npz")
        cases = choose_cases(images, masks, flags, originally_trained)
        source_ids = scene_sources(manifest)
        for c in cases:
            c["source_ids"] = source_ids[c["date"]]
        cases_by_year[year] = cases
        lineage[str(year)] = digest
        print(f"{year}: withheld {', '.join(c['date'] for c in cases)}", flush=True)
    held_out = {c["date"] for cases in cases_by_year.values() for c in cases}
    ridge, boosting, training = train(args.cache, held_out, args.workers, years=YEARS)
    for year in training.values():
        if held_out.intersection(year["available_dates"]):
            raise RuntimeError("A held-out acquisition entered training")
    ridge.save(output / "ridge.npz")
    dump(boosting, output / "boosting.joblib", compress=3)
    fields.to_file(output / "fields.gpkg", layer="fields")
    (output / "density").mkdir()
    per_date, annual, yearly_data = [], [], {}
    for year, cases in cases_by_year.items():
        _, images, _ = read_cache(args.cache / f"clayton_{year}.npz", year)
        flags = load_qa(args.qa / f"clayton_{year}_qa.npz")
        restorer = Restorer({k: v for k, v in images.items() if k not in held_out}, ridge, boosting)
        year_rows = []
        pieces = {fid: {name: [] for name in LABELS} for fid in masks}
        for case in cases:
            day = case["date"]
            truth = images[day]
            prediction, origins, details = restorer.run(day, np.full_like(truth, np.nan))
            if held_out.intersection(details["temporal_dates"]) or details["reference_date"] != case["expected_reference_date"]:
                raise RuntimeError(f"Held-out prediction input audit failed on {day}")
            case.update(details)
            rows, data = score_case(day, output / "dates" / day, truth, flags[day], prediction, origins, masks)
            year_rows.extend({"reference_date": details["reference_date"], **row} for row in rows)
            for fid, series in data.items():
                for name, values in series.items():
                    pieces[fid][name].append(values)
        samples = {fid: {name: np.concatenate(values) for name, values in series.items()} for fid, series in pieces.items()}
        summary = [annual_score(year, fid, data, year_rows) for fid, data in samples.items()]
        per_date.extend(year_rows)
        annual.extend(summary)
        yearly_data[year] = (samples, summary)
        print(f"{year}: scored matched original and estimated NDVI", flush=True)

    groups = [data for samples, _ in yearly_data.values() for data in samples.values() if data["original"].size]
    low = min(series.min() for data in groups for series in data.values())
    high = max(series.max() for data in groups for series in data.values())
    extent = max(np.max(np.abs(data[m] - data["original"])) for data in groups for m in METHODS)
    scales = (np.linspace(low - .16, high + .16, 601), np.linspace(-extent - .1, extent + .1, 601))
    for year, (samples, summary) in yearly_data.items():
        draw_year(output / "density" / f"{year}.png", year, cases_by_year[year], samples, summary, scales)
    write_csv(output / "matched_metrics_by_date_and_field.csv", per_date)
    write_csv(output / "matched_metrics_by_year_and_field.csv", annual)
    report = {
        "test_dates": sorted(held_out), "training_dates": list(ridge.training_dates),
        "training_pixel_dates": ridge.training_pixel_dates, "training_audit": training,
        "annual_cases": cases_by_year, "input_sha256": lineage,
        "ndvi_bandwidth": NDVI_BANDWIDTH, "error_bandwidth": ERROR_BANDWIDTH,
        "cloud_method": "Landsat QA_PIXEL cloud, dilated cloud and OLI cirrus flags. Shadow is a separate exclusive class. "
                        "Flags apply only to pixels with no valid reflectance in the original daily mosaic.",
    }
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "README.txt").write_text(
        "CLAYTON CLOUDY LANDSAT HOLDOUT | NDVI PROBABILITY DENSITIES, 2005-2026\n\n"
        f"Withheld {len(held_out)} cloudy acquisitions jointly and refit ridge and neighborhood boosting "
        f"on {len(ridge.training_dates)} eligible acquisition dates. Each target image was blank across the study grid at inference. "
        "Cloud flags and withheld original NDVI entered date selection and evaluation only.\n\n"
        "Dates were chosen before fitting. The pool requires at least 25% valid NDVI in each field and a QA cloud or cloud-shadow flag "
        "on the study grid where the original reflectance is absent. Selection favors two-sided support and clouds or shadow inside "
        "the three fields. Some dates are cloudy elsewhere on the study grid. Counts by field are in the CSVs.\n\n"
        "The original valid NDVI footprint masks both model TIFFs. The common score mask then keeps only field pixels with valid "
        "original, ridge and boosting NDVI. Original and predicted density curves use exactly that same set. Real cloud-covered "
        "pixels have no same-date Landsat reference. These results evaluate reconstruction of the originally observable part "
        "of cloudy scenes. The temporal estimates use earlier and later dates.\n\n"
        "The paired error is restored minus original NDVI. The Gaussian densities use fixed bandwidths of 0.04 for NDVI and 0.025 "
        "for its errors, with the same horizontal axes across years. Annual RMSE pools pixel-date errors. Density agreement alone "
        "does not measure pixel accuracy. The CSVs also report signed bias, MAE and empirical Wasserstein distance. "
        "Direct prediction counts show where the learner was used instead of its fallback.\n\n"
        "Source QA: https://www.usgs.gov/landsat-missions/landsat-collection-2-quality-assessment-bands\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--qa", type=Path, default=QA_CACHE)
    parser.add_argument("--fields", type=Path, default=DEFAULT_FIELDS)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Choose a fresh output folder and a positive worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cloudy_density_", dir=args.output.parent) as temporary:
        target = Path(temporary) / args.output.name
        target.mkdir()
        with threadpool_limits(limits=args.workers):
            run(args, target)
        target.rename(args.output)
