#!/usr/bin/env python3
"""Make a joint 2005–2026 training split with annual whole-acquisition Clayton tests."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from joblib import dump
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import COLORS, METHODS, Restorer, read_fields, save_image
from scripts.collect_ndvi_inputs import GRID, SPRING_FALL_CACHE
from scripts.export_ndvi_timeseries import write_csv
from scripts.run_acquisition_holdout import (
    DEFAULT_DATES, DEFAULT_FIELDS, DEFAULT_MODEL_MANIFEST, FULL_GRID, WINDOW,
    draw_panels, export_date, read_landsat, summarize, train,
)
from scripts.run_daily_ndvi import read_cache
from stair.landsat_harmonization import scene_sources
from stair.ndvi import ndvi

YEARS = range(2005, 2027)
DEFAULT_OUTPUT = ROOT / "outputs/field_validation/clayton_2005_2026_acquisition_holdout"
EXACT_THREE_OUTPUT = ROOT / "outputs/field_validation/clayton_2005_2026_three_dates_per_year"
MODERATE_OUTPUT = ROOT / "outputs/field_validation/clayton_2005_2026_moderate_cloud_holdout"
MODERATE_BAND = (.20, .60)
MODERATE_SELECTION_RULE = (
    "Use exactly three March–October acquisitions per year with confirmed original cloud or shadow and "
    "observed NDVI in every study field. Measure cloud and shadow on the whole Clayton chip, after accounting "
    "for valid same-day Landsat observations. Prefer the largest number of dates in the 20–60% band. "
    "Within that count, prefer triplets with at least half of each observed field supported by two-sided "
    "observations after joint exclusion, and prefer exceptions closer to the band. Use only QA, dates and "
    "observation availability for selection. Report out-of-band dates separately."
)
SELECTION_RULE = (
    "Use the March–October dates with valid Landsat NDVI throughout all three fields. "
    "If fewer than two exist, allow dates with at least 55% observed NDVI in every field, marked as partial truth. "
    "Prefer splits that retain a 95%-clear independent reference within 21 days and two-sided reflectance "
    "support within 32 days on at least 90% of observed pixels in every field on every date. "
    "If that standard cannot be met, prefer splits that retain two-sided support on at least half the observed pixels "
    "in every field and date. Within each support tier, rank by number of dates, available references, previous "
    "training membership, chip completeness (or minimum observed coverage for partial-truth dates), seasonal "
    "spread, and then coverage. Use the original three demonstration dates in 2024. "
    "No model predictions or errors inform the split."
)
EXACT_THREE_SELECTION_RULE = (
    "Select exactly three March–October acquisitions per year. Prefer complete observed NDVI "
    "in all three fields. If fewer than three such dates exist, include dates with at least 55% observed "
    "NDVI in every field and label incomplete observations as partial truth. Prefer triplets with "
    "two-sided support after joint exclusion, independent references, original training membership "
    "and clear observations. Preserve the original 2024 demonstration dates. Selection uses "
    "observation availability and quality without looking at reconstruction scores."
)


def bits(mask):
    return int.from_bytes(np.packbits(mask).tobytes(), "big")


def select_year(images, year, masks, original_dates, *, exact_three=False, prefer_complete_chip=False):
    """Choose a joint set for one year, checking support after removing every candidate in the set."""
    days = list(images)
    ordinals = [date.fromisoformat(day).toordinal() for day in days]
    field = np.logical_or.reduce(tuple(masks.values()))
    masks_flat = {fid: mask[field] for fid, mask in masks.items()}
    field_bits = [bits(mask) for mask in masks_flat.values()]
    field_sizes = [int(mask.sum()) for mask in masks_flat.values()]
    valid_arrays = {day: np.isfinite(values).all(axis=0) for day, values in images.items()}
    valid_bits = {day: bits(mask[field]) for day, mask in valid_arrays.items()}
    fractions = {day: float(mask.mean()) for day, mask in valid_arrays.items()}
    candidates = {}
    for i, day in enumerate(days):
        if not f"{year}-03-01" <= day < f"{year}-11-01":
            continue
        truth = bits(np.isfinite(ndvi(images[day])[0][field]))
        counts = [(truth & mask).bit_count() for mask in field_bits]
        if any(n / size < .55 for n, size in zip(counts, field_sizes)):
            continue
        offsets = [value - ordinals[i] for value in ordinals]
        candidates[day] = {
            "truth": truth, "counts": counts,
            "before": [key for key, offset in zip(days, offsets) if -WINDOW <= offset < 0],
            "after": [key for key, offset in zip(days, offsets) if 0 < offset <= WINDOW],
            "references": sorted(
                (abs(offset), offset > 0, key) for key, offset in zip(days, offsets)
                if 0 < abs(offset) <= 21 and fractions[key] >= .95
            ),
        }

    full = [day for day, info in candidates.items() if info["counts"] == field_sizes]
    minimum = 3 if exact_three else 2
    partial = len(full) < minimum
    pool = list(candidates) if partial else full
    if len(pool) < minimum:
        raise ValueError(f"{year} has {len(pool)} usable test dates but needs {minimum}")

    def assess(chosen):
        excluded = set(chosen)
        assessments = []
        for day in chosen:
            info = candidates[day]
            neighbors = []
            for direction in ("before", "after"):
                support = 0
                for key in info[direction]:
                    if key not in excluded:
                        support |= valid_bits[key]
                neighbors.append(support)
            paired = neighbors[0] & neighbors[1] & info["truth"]
            supported = [(paired & mask).bit_count() for mask in field_bits]
            reference = next((key for _, _, key in info["references"] if key not in excluded), None)
            assessments.append({
                "date": day, "source_chip_valid_fraction": fractions[day],
                "truth_field_pixels": dict(zip(masks, info["counts"])),
                "two_sided_truth_pixels": dict(zip(masks, supported)), "expected_reference_date": reference,
                "original_training_target": day in original_dates,
                "partial_truth": info["counts"] != field_sizes,
            })
        return assessments

    def rank(assessments):
        min_support = min(
            n / v for a in assessments for n, v in
            zip(a["two_sided_truth_pixels"].values(), a["truth_field_pixels"].values())
        )
        refs = sum(a["expected_reference_date"] is not None for a in assessments)
        n = len(assessments)
        min_truth = min(v / size for a in assessments for v, size in zip(a["truth_field_pixels"].values(), field_sizes))
        season_bins = len({(date.fromisoformat(a["date"]).month - 3) // 3 for a in assessments})
        ranking = (
            refs == n and min_support >= .90, min_support >= .50, n, refs,
            sum(a["original_training_target"] for a in assessments),
            sum(a["source_chip_valid_fraction"] == 1 for a in assessments) if not partial else min_truth,
            season_bins, min_support, min_truth,
            sum(a["source_chip_valid_fraction"] for a in assessments),
        )
        if prefer_complete_chip:
            observed = sum(sum(a["truth_field_pixels"].values()) for a in assessments)
            complete = sum(sum(a["two_sided_truth_pixels"].values()) == sum(field_sizes) for a in assessments)
            scorable = sum(any(a["two_sided_truth_pixels"].values()) for a in assessments)
            full_observed = sum(not a["partial_truth"] for a in assessments)
            ranking = (scorable, full_observed, observed, complete, min_support) + ranking
        return ranking

    if prefer_complete_chip:
        selected = max((assess(days) for days in combinations(pool, minimum)), key=rank)
        if any(not any(case["two_sided_truth_pixels"].values()) for case in selected) and pool == full:
            selected = max((assess(days) for days in combinations(candidates, minimum)), key=rank)
        partial = any(case["partial_truth"] for case in selected)
    elif year == 2024 and set(DEFAULT_DATES) <= set(pool):
        selected = assess(DEFAULT_DATES)
    elif exact_three:
        required = full if partial else []
        remaining = [day for day in pool if day not in required]
        triplets = (tuple(sorted((*required, *days))) for days in combinations(remaining, 3 - len(required)))
        selected = max((assess(days) for days in triplets), key=rank)
    else:
        selected = max((assess(days) for count in (3, 2) for days in combinations(pool, count)), key=rank)
    return selected, {"year": year, "complete_field_truth_candidates": len(full),
                      "partial_truth_pool_used": partial, "selected_dates": len(selected)}


def pooled_scores(rows):
    """Aggregate matched NDVI errors across fields, weighting by shared pixels."""
    results = []
    for method in (name for name in METHODS if name != "original"):
        selected = [row for row in rows if row["method"] == method]
        scored = [row for row in selected if row["common_scored_pixels"]]
        pixels = sum(row["common_scored_pixels"] for row in scored)
        truth = sum(row["truth_valid_pixels"] for row in selected)
        results.append({
            "method": method, "scored_pixel_dates": pixels, "observed_pixel_dates": truth,
            "scored_fraction": pixels / truth if truth else None,
            "rmse": float(np.sqrt(sum(row["squared_error_sum"] for row in scored) / pixels)) if pixels else None,
            "mae": sum(row["mae"] * row["common_scored_pixels"] for row in scored) / pixels if pixels else None,
            "bias": sum(row["bias"] * row["common_scored_pixels"] for row in scored) / pixels if pixels else None,
            "direct_pixels": sum(row["nominal_scored_pixels"] for row in scored),
            "fallback_pixels": sum(row["fallback_scored_pixels"] for row in scored),
        })
    return results


def draw_annual(output, summary, masks):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(len(masks), 2, figsize=(14, 9), sharex=True, squeeze=False, layout="constrained")
    for index, fid in enumerate(masks):
        left, right = axes[index]
        for method in ("temporal", "ridge", "boosting"):
            rows = [r for r in summary if r["field_id"] == fid and r["method"] == method]
            years = [r["year"] for r in rows]
            left.plot(years, [r["pixel_rmse"] for r in rows], "o-", lw=1, ms=3, color=COLORS[method], label=METHODS[method])
            if method == "temporal":
                right.plot(years, [100 * r["scored_pixel_dates"] / r["possible_pixel_dates"] for r in rows],
                           "o-", lw=1, ms=3, color=COLORS[method], label="Paired scored area")
            else:
                right.plot(years, [100 * r["nominal_scored_pixels"] / r["possible_pixel_dates"] for r in rows],
                           "o-", lw=1, ms=3, color=COLORS[method], label=METHODS[method] + " direct")
        left.set_ylabel(f"{fid} | NDVI RMSE")
        right.set_ylabel(f"{fid} | Coverage (%)")
        right.set_ylim(-3, 105)
        for ax in (left, right):
            for year in {r["year"] for r in summary if r["truth_status"] == "partial truth"}:
                ax.axvspan(year - .35, year + .35, color="#e5c585", alpha=.38)
            ax.grid(alpha=.23)
    axes[0, 0].set_title("Pixel RMSE on identical observed and reconstructed pixels")
    axes[0, 1].set_title("Share of all field pixel-dates scored or directly predicted")
    for ax in axes[0]:
        ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xticks(list(YEARS)[::2] + [2026])
        ax.tick_params(axis="x", labelrotation=40)
        ax.set_xlabel("Acquisition year")
    fig.suptitle("Clayton field NDVI | Withheld Landsat acquisitions, 2005–2026\n"
                 "Shading indicates years with partial observed field reference.")
    fig.savefig(output / "annual_comparison.png", dpi=160)
    plt.close(fig)


def draw_holdout_calendar(output, cases):
    from matplotlib import dates as mdates, pyplot as plt

    figure, timeline = plt.subplots(figsize=(13, 9))
    figure.subplots_adjust(left=.105, right=.65, top=.89, bottom=.085)
    figure.text(.105, .966, "Three Landsat acquisitions withheld each year",
                fontsize=21, weight="bold", color="#192735")
    figure.text(.105, .934, "Clayton 2005–2026   |   March–October holdouts   |   All selected dates excluded jointly",
                fontsize=11, color="#455766")
    years = sorted({int(case["date"][:4]) for case in cases})
    timeline.set_yticks(range(len(years)), years)
    timeline.set_ylim(len(years) - .45, -.65)
    timeline.set_xlim(date(2000, 2, 27), date(2000, 11, 3))
    timeline.set_xticks([date(2000, month, 1) for month in range(3, 11)])
    timeline.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    timeline.grid(axis="x", color="#dbe5ed")
    timeline.set_axisbelow(True)
    for spine in timeline.spines.values():
        spine.set_visible(False)
    timeline.tick_params(length=0, pad=7)
    cloud_cohort = "cloud_class" in cases[0]
    for index, year in enumerate(years):
        selected = [case for case in cases if case["date"].startswith(str(year))]
        if index % 2 == 0:
            timeline.axhspan(index - .5, index + .5, color="#f4f7f9", zorder=0)
        for column, case in enumerate(selected):
            day = date.fromisoformat(case["date"])
            marked = case["cloud_class"] != "moderate" if cloud_cohort else case["partial_truth"]
            color = "#a35316" if marked else "#176d80"
            timeline.scatter(day.replace(year=2000), index, c=color, marker="D" if marked else "o", s=32, zorder=3)
            figure.text(.711 + .086 * column, timeline.transData.transform((0, index))[1] / figure.bbox.height,
                        f"{day:%b %d}" if not cloud_cohort else f"{day:%b %d}  {case['cloud_shadow_fraction']:.1%}",
                        va="center", color=color, fontsize=8 if cloud_cohort else 9)
    figure.text(.711, .905, "First date       Second date      Third date",
                fontsize=10, weight="bold", color="#192735")
    legend = ("Teal circles mark 20–60% cloud/shadow. Orange diamonds indicate out-of-range acquisitions."
              if cloud_cohort else
              "Teal circles mark complete field reference. Orange diamonds mark partial Landsat reference.")
    figure.text(.105, .030, legend,
                fontsize=10, color="#455766")
    figure.savefig(output / "holdout_calendar.png", dpi=170)
    plt.close(figure)


def run(args, output):
    import sklearn

    cloud_qa = {}
    if args.moderate_cloud:
        from scripts.run_cloudy_acquisition_density import choose_cases, cloud_footprint, load_qa

    fields, masks = read_fields(args.fields)
    original = json.loads(args.model_manifest.read_text())
    original_dates = set(original["training"]["twenty_full"]["dates"])
    cases, annual_audit, checksums = [], [], {}
    for year in YEARS:
        path = args.cache / f"clayton_{year}.npz"
        with path.open("rb") as stream:
            checksums[str(year)] = hashlib.file_digest(stream, "sha256").hexdigest()
        recorded = original["input_sha256"].get(str(year))
        if year <= 2024 and checksums[str(year)] != recorded:
            raise ValueError(f"Historical archive checksum differs for {year}")
        landsat = read_landsat(args.cache, year)
        if args.moderate_cloud:
            name = f"clayton_{year}_qa.npz"
            qa = load_qa(args.qa / name)
            path = args.supplemental_qa / name if args.supplemental_qa else None
            if path is not None and path.is_file():
                qa.update(load_qa(path))
            cloud_qa[year] = qa
            audit = {"year": year, "qa_candidate_dates": len(qa)}
            cases_year = choose_cases(landsat, masks, qa, original_dates, cloud_band=MODERATE_BAND,
                                      candidate_audit=audit)
            for case in cases_year:
                counts = case["original_valid_pixels"]
                case.update(
                    truth_field_pixels=counts,
                    source_chip_valid_fraction=float(np.isfinite(landsat[case["date"]]).all(axis=0).mean()),
                    partial_truth=any(counts[fid] < mask.sum() for fid, mask in masks.items()),
                )
            # Keep JSON flags as native Python booleans.
            audit.update(selected_dates=len(cases_year), selected_moderate=sum(
                case["cloud_class"] == "moderate" for case in cases_year))
            print(f"{year}: {audit['selected_moderate']} moderate of {len(cases_year)} dates", flush=True)
        else:
            cases_year, audit = select_year(landsat, year, masks, original_dates, exact_three=args.exact_three)
            print(f"{year}: selected {', '.join(case['date'] for case in cases_year)}"
                  f" ({len(cases_year)} tests; {audit['complete_field_truth_candidates']} full-field candidates)",
                  flush=True)
        cases.extend(cases_year)
        annual_audit.append(audit)
    held_out = {case["date"] for case in cases}
    if args.exact_three and (len(held_out) != 3 * len(YEARS) or any(
            audit["selected_dates"] != 3 for audit in annual_audit)):
        raise RuntimeError("The joint holdout must contain exactly three distinct dates for each year")
    ridge, boosting, history = train(
        args.cache, held_out, args.workers, years=YEARS, blank_target=args.exact_three)
    for year in history.values():
        available = set(year["available_dates"])
        if available & held_out or any(c["date"] not in available or c["reference_date"] not in available
                                       for c in year["training_cases"]):
            raise RuntimeError("A held-out acquisition entered training")
    if held_out & set(ridge.training_dates):
        raise RuntimeError("A held-out acquisition entered the ridge model")
    ridge.save(output / "ridge.npz")
    dump(boosting, output / "boosting.joblib", compress=3)
    fields.to_file(output / "fields.gpkg", layer="fields")
    rows, annual_summary = [], []
    for year in YEARS:
        manifest, images, _ = read_cache(args.cache / f"clayton_{year}.npz", year)
        scenes = scene_sources(manifest)
        restorer = Restorer({day: array for day, array in images.items() if day not in held_out}, ridge, boosting)
        year_rows = []
        for case in (c for c in cases if c["date"].startswith(str(year))):
            day = case["date"]
            dummy = np.full((2, GRID["dimensions"][1], GRID["dimensions"][0]), np.nan, dtype=np.float32)
            predictions, origins, details = restorer.run(day, dummy)
            for name in ("global", "adaptive"):
                np.testing.assert_array_equal(predictions[name], predictions["temporal"])
            if (details["reference_date"] != case["expected_reference_date"]
                    or held_out.intersection(details["temporal_dates"])):
                raise RuntimeError(f"Prediction inputs failed the split audit on {day}")
            scored, truth, values, errors = export_date(
                output / "dates" / day, day, images[day], dummy, predictions, origins, masks,
                export_reflectance=args.exact_three)
            cloud_columns = {}
            if args.moderate_cloud:
                cloud, shadow = cloud_footprint(images[day], cloud_qa[year][day])
                footprint = np.where(cloud, 1, np.where(shadow, 2, 0))
                save_image(output / "dates" / day / "withheld_cloud_shadow.tif", footprint, FULL_GRID,
                           ["0 other, 1 cloud, 2 shadow"])
                cloud_columns = {key: case[key] for key in ("cloud_class", "cloud_shadow_fraction")}
            case.update(details, scene_ids=scenes[day], target_input_valid_pixels=0)
            case_status = "partial truth" if case["partial_truth"] else "complete field truth"
            year_rows.extend({"year": year, "truth_status": case_status, "reference_date": details["reference_date"],
                              **cloud_columns, **row}
                             for row in scored)
            draw_panels(output, day, truth, values, errors, masks, partial_truth=case["partial_truth"])
        rows.extend(year_rows)
        annual_summary.extend({"year": year, "truth_status": "partial truth" if any(
            r["truth_status"] == "partial truth" for r in year_rows) else "complete field truth", **row}
                              for row in summarize(year_rows, masks, allow_empty=True))
        print(f"{year}: reconstructed and scored all selected dates", flush=True)

    write_csv(output / "per_field_date_metrics.csv", rows)
    write_csv(output / "annual_field_metrics.csv", annual_summary)
    write_csv(output / "annual_selection_summary.csv", annual_audit)
    eligible = [r for r in rows if r["truth_status"] == "complete field truth"]
    write_csv(output / "pooled_complete_field_metrics.csv", summarize(eligible, masks, allow_empty=args.moderate_cloud))
    if args.exact_three:
        draw_holdout_calendar(output, cases)
        write_csv(output / "holdout_dates.csv", [{
            "year": case["date"][:4], "date": case["date"],
            "truth_status": "partial truth" if case["partial_truth"] else "complete field truth",
            "reference_date": case["reference_date"],
            "observed_field_pixels": sum(case["truth_field_pixels"].values()),
            "chip_valid_fraction": case["source_chip_valid_fraction"],
            "was_original_training_target": case["original_training_target"],
            **({key: case[key] for key in ("cloud_class", "cloud_shadow_fraction", "chip_cloud_pixels", "chip_shadow_pixels")}
               if args.moderate_cloud else {}),
        } for case in cases])
        write_csv(output / "pooled_date_metrics.csv", [
            {"date": case["date"], **scores}
            for case in cases for scores in pooled_scores([r for r in rows if r["date"] == case["date"]])
        ])
        groups = [("all held-out dates", rows), ("complete field truth", eligible)]
        if args.moderate_cloud:
            groups.extend((category, [r for r in rows if r["cloud_class"] == category])
                          for category in ("moderate", "lighter", "heavier"))
        write_csv(output / "pooled_model_metrics.csv", [
            {"scope": scope, **scores}
            for scope, group in groups
            for scores in pooled_scores(group)
        ])
    full_chip = sum(case["source_chip_valid_fraction"] == 1 and not case["partial_truth"] for case in cases)
    complete_fields = sum(not case["partial_truth"] for case in cases)
    no_reference = sum(case["reference_date"] is None for case in cases)
    draw_annual(output, annual_summary, masks)
    report = {
        "grid": GRID, "test_years": list(YEARS), "test_dates": sorted(held_out), "cases": cases,
        "fields": [{"field_id": fid, "pixels": int(mask.sum())} for fid, mask in masks.items()],
        "annual_selection": annual_audit,
        "selection_rule": (MODERATE_SELECTION_RULE if args.moderate_cloud else
                           EXACT_THREE_SELECTION_RULE if args.exact_three else SELECTION_RULE),
        "dates_per_year": 3 if args.exact_three else None,
        "training_target": "blank acquisition" if args.exact_three else "partial cloud gap",
        "training_dates": list(ridge.training_dates), "training_pixel_dates": ridge.training_pixel_dates,
        "training_audit": history, "training_cache_sha256": checksums, "sklearn_version": sklearn.__version__,
        "split": "One model fit excludes all selected dates from labels, training features and prediction inputs",
        "field_boundaries": "2025 candidate polygons are fixed footprints in all years; crop identification and historic boundaries were not inferred",
        "archive": "QA-screened Collection 2 mission-native Landsat NIR and Red reflectance",
        "reference_threshold": .95, "reference_window_days": 21, "temporal_window_days_each_side": WINDOW,
        "summary": annual_summary,
    }
    if args.moderate_cloud:
        report.update(cloud_cover_band=MODERATE_BAND, cloud_class_totals={
            category: sum(case["cloud_class"] == category for case in cases)
            for category in ("moderate", "lighter", "heavier")
        })
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "README.txt").write_text(
        "CLAYTON WHOLE-ACQUISITION HOLDOUT | 2005–2026\n\n"
        f"{len(held_out)} acquisition dates were withheld jointly. Ridge and neighborhood boosting were refit on "
        f"{len(ridge.training_dates)} eligible dates and {ridge.training_pixel_dates:,} training pixel-dates.\n"
        f"The original observations cover all three fields on {complete_fields} dates, including {full_chip} dates "
        f"with complete chip reflectance. {no_reference} dates lack a qualifying independent reference.\n"
        "Every held-out target is a blank two-band scene across the 167 by 167 study grid. The original Landsat "
        "image contributes the scoring reference. The three current polygons are fixed footprints.\n"
        "Each comparison uses the same observed and reconstructed pixels for all methods within a field and date. "
        "Annual pixel RMSE pools squared errors and divides by the number of scored pixel-dates before taking the square root. "
        "Field-mean RMSE requires complete paired coverage in each contributing date.\n"
        "Global and adaptive stages use the temporal fallback because the target has no clear pixels for offset estimation. "
        "The learned models can apply a correction where a separate reference and predictors are valid. "
        "Nominal and fallback pixel counts are separate; temporal interpolation requires observations before and after the target.\n"
        + ("Cloud/shadow coverage is measured across the Clayton chip. Only QA-clear observed field pixels with paired predictions "
           "enter accuracy scores. Consult holdout_dates.csv for out-of-band dates and withheld_cloud_shadow.tif for the original "
           "QA footprint. The moderate cohort is reported separately in pooled_model_metrics.csv.\n\n" if args.moderate_cloud else
        "The 2012 archive has no complete three-field reference. Its entire target scenes are blanked as usual, but the original "
        "reference is partial. The standard reference threshold is unchanged. Coverage and direct learner availability "
        "should be checked before comparing annual scores. The pooled complete-field metrics exclude 2012 partial cases.\n\n")
        + f"Date selection. {report['selection_rule']}\n\n"
        "Open acquisition_holdout.qgz and choose a year and date. Project layouts contain comparison maps. "
        "The dates folders contain both reflectance bands, the dummy and original NDVI, restored NDVI, signed errors, mask and origin layers. "
        "The CSVs contain yearly coverage and scores plus every date, field, and method. run.json records the full split and reference audit.\n"
        "The measurements are retrospective. Historical crop labels and field boundaries "
        "were not reconstructed. Date selection favors available truth and reconstruction support. Differences between "
        "years can reflect observation spacing, weather, QA coverage or sensor changes.\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--fields", type=Path, default=DEFAULT_FIELDS)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--exact-three", action="store_true",
                        help="Hold out exactly three dates per year and train on blank-acquisition inputs")
    parser.add_argument("--moderate-cloud", action="store_true",
                        help="Select exactly three cloudy dates per year using Landsat QA")
    parser.add_argument("--qa", type=Path, default=SPRING_FALL_CACHE.parent / "cloud_holdout_qa")
    parser.add_argument("--supplemental-qa", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.exact_three |= args.moderate_cloud
    args.output = args.output or (MODERATE_OUTPUT if args.moderate_cloud else
                                  EXACT_THREE_OUTPUT if args.exact_three else DEFAULT_OUTPUT)
    if args.output.exists() or args.workers < 1:
        parser.error("Use a fresh output directory and a positive worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".annual_holdout_", dir=args.output.parent) as temporary:
        work = Path(temporary) / args.output.name
        work.mkdir()
        with threadpool_limits(limits=args.workers):
            run(args, work)
        work.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
