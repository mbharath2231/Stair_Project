#!/usr/bin/env python3
"""Export matched Original, Ridge and Boosting sheets from the annual Landsat holdout."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import read_fields, window_for
from scripts.export_ndvi_timeseries import write_csv
from scripts.run_annual_acquisition_holdout import DEFAULT_OUTPUT as HOLDOUT

OUTPUT = HOLDOUT.parent / "clayton_2005_2026_matched_comparison"
COLUMNS = ("Original Landsat NDVI", "Ridge regression fill", "Neighborhood boosting fill")
METHODS = ("ridge", "boosting")
LAYERS = ("truth_NDVI", "ridge_NDVI", "boosting_NDVI", "score_mask", "withheld_reflectance")
NDVI_RANGE = (-.2, 1.)
PALETTE = ("#440154", "#443983", "#31688e", "#21918c", "#35b779", "#90d743", "#fde725")


def read_band(path):
    with rasterio.open(path) as source:
        return source.read(1, masked=True).astype(np.float64).filled(np.nan)


def paired_scores(day, rasters, masks, common, source_metrics):
    """Recompute errors from the delivered rasters and check against the model report."""
    if (common & ~np.logical_or.reduce(tuple(masks.values()))).any():
        raise ValueError(f"The score mask includes pixels outside the fields on {day}")
    if any(not np.isfinite(image[common]).all() for image in rasters):
        raise ValueError(f"The score mask includes missing values on {day}")
    rows = []
    for field, field_mask in masks.items():
        use = field_mask & common
        original, ridge, boosting = (image[use] for image in rasters)
        n = int(use.sum())
        row = {"year": int(day[:4]), "date": day, "field_id": field,
               "truth_status": source_metrics[day, field, "ridge"]["truth_status"],
               "field_pixels": int(field_mask.sum()), "scored_pixels": n,
               "observed_pixels": int(np.isfinite(rasters[0][field_mask]).sum()),
               "original_mean_ndvi": float(original.mean()) if n else None}
        for method, prediction in zip(METHODS, (ridge, boosting)):
            earlier = source_metrics[day, field, method]
            squared_error = float(np.square(prediction - original).sum())
            rmse = float(np.sqrt(squared_error / n)) if n else None
            if int(earlier["common_scored_pixels"]) != n or (
                n and not np.isclose(rmse, float(earlier["rmse"]), atol=1e-7, rtol=0)
            ) or (not n and earlier["rmse"]):
                raise ValueError(f"Report and GeoTIFFs disagree on {day}, {field}, {method}")
            row[f"{method}_mean_ndvi"] = float(prediction.mean()) if n else None
            row[f"{method}_rmse"] = rmse
            row[f"{method}_squared_error_sum"] = squared_error
            row[f"{method}_fallback_scored_pixels"] = int(earlier["fallback_scored_pixels"])
        rows.append(row)
    return rows


def annual_scores(date_rows, fields):
    rows = []
    for field in fields:
        records = [r for r in date_rows if r["field_id"] == field]
        n = sum(r["scored_pixels"] for r in records)
        row = {"year": records[0]["year"], "field_id": field, "test_dates": len(records),
               "truth_status": records[0]["truth_status"],
               "possible_pixel_dates": sum(r["field_pixels"] for r in records),
               "observed_pixel_dates": sum(r["observed_pixels"] for r in records),
               "scored_pixel_dates": n}
        for method in METHODS:
            squared_error = sum(r[f"{method}_squared_error_sum"] for r in records)
            row[f"{method}_rmse"] = float(np.sqrt(squared_error / n)) if n else None
            row[f"{method}_fallback_scored_pixel_dates"] = sum(
                r[f"{method}_fallback_scored_pixels"] for r in records)
        rows.append(row)
    return rows


def number(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def square_panel(array, fill):
    """Pad the shorter dimension to keep map titles and captions aligned."""
    side = max(array.shape)
    gaps = [side - length for length in array.shape]
    padding = [(gap // 2, gap - gap // 2) for gap in gaps]
    return np.pad(array, padding, constant_values=fill)


def draw_sheet(path, year, cases, views, results, annual, masks):
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    palette = LinearSegmentedColormap.from_list("matched_ndvi", PALETTE)
    palette.set_bad("#dde3e9")
    norm = Normalize(*NDVI_RANGE)
    foreground, muted = "#172637", "#45596d"
    count = len(cases)
    partial = any(c.get("partial_truth") for c in cases)
    fig = plt.figure(figsize=(16.5, 2.6 + 2.36 * count), facecolor="white")
    main = fig.add_gridspec(
        count + 3, 1, height_ratios=[.90] + [2.06] * count + [.31, .84],
        left=.032, right=.968, top=.969, bottom=.036, hspace=.22,
    )
    header = fig.add_subplot(main[0])
    header.axis("off")
    header.text(0, .95, f"{year}  |  Clayton Landsat holdout", fontsize=24, weight="bold",
                color=foreground, va="top")
    subtitle = ("Partial original observations in 2012 • matched pixels only" if partial
                else f"{count} acquisitions • matched pixels only • 30 m Landsat NDVI")
    header.text(0, .48, subtitle, fontsize=11, color=muted, va="top")
    for column, label in enumerate(COLUMNS):
        header.text((column + .5) / 3, .015, label, ha="center", va="bottom",
                    fontsize=13, color=foreground, weight="bold")

    windows = {field: window_for(mask, margin=2).toslices() for field, mask in masks.items()}
    for index, case in enumerate(cases, 1):
        date = case["date"]
        rasters, common = views[date]
        grid = main[index].subgridspec(2, 3, height_ratios=[.19, 1], hspace=.12, wspace=.10)
        date_line = fig.add_subplot(grid[0, :])
        date_line.axis("off")
        note = "  ·  Both models use temporal fallback" if case["reference_date"] is None else ""
        date_line.text(0, .56, date + note, fontsize=11, va="center", weight="bold", color=foreground)
        for column, image in enumerate(rasters):
            fields = grid[1, column].subgridspec(1, len(masks), wspace=.22)
            for k, (field, field_mask) in enumerate(masks.items()):
                ax = fig.add_subplot(fields[0, k])
                window = windows[field]
                shown = square_panel(np.where(common & field_mask, image, np.nan)[window], np.nan)
                ax.imshow(shown, cmap=palette, norm=norm, interpolation="nearest")
                footprint = square_panel(field_mask[window].astype(float), 0.)
                ax.contour(footprint, levels=[.5], colors=[muted], linewidths=.48)
                ax.set_title(field, fontsize=10, pad=3, color=foreground)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                row = results[date, field]
                if column == 0:
                    label = f"{row['scored_pixels']:,}/{row['field_pixels']:,} scored"
                else:
                    key = METHODS[column - 1]
                    label = f"RMSE {number(row[f'{key}_rmse'])}"
                ax.set_xlabel(label, fontsize=9.2, labelpad=3, color=foreground)

    legend_area = fig.add_subplot(main[-2])
    legend_area.axis("off")
    bar = legend_area.inset_axes([.16, .57, .32, .27])
    legend_area.text(.005, .71, "Shared NDVI scale", va="center", fontsize=10, color=foreground)
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=palette), cax=bar, orientation="horizontal",
                           ticks=(-.2, 0, .2, .4, .6, .8, 1))
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=8, length=2, pad=1)
    legend_area.text(.52, .71, "Gray shows pixels outside the paired score mask", va="center",
                     fontsize=10, color=muted)

    summary = fig.add_subplot(main[-1])
    summary.axis("off")
    summary.axhline(.99, color="#d4dde4", lw=1)
    summary.text(.005, .82, "Annual pixel RMSE", fontsize=11, weight="bold", color=foreground)
    summary.text(.005, .41, "Pooled across the dates shown", fontsize=9, color=muted)
    for k, row in enumerate(annual):
        x = .235 + .255 * k
        caption = (f"{row['field_id']}   ·   {row['scored_pixel_dates']:,}/{row['possible_pixel_dates']:,} pairs\n"
                   f"Ridge {number(row['ridge_rmse'])}     Boosting {number(row['boosting_rmse'])}")
        summary.text(x, .80, caption, fontsize=10.5, color=foreground, va="top", linespacing=1.5)
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


def export(source, output):
    report = json.loads((source / "run.json").read_text())
    with (source / "per_field_date_metrics.csv").open(newline="") as stream:
        metrics = {(r["date"], r["field_id"], r["method"]): r for r in csv.DictReader(stream)}
    with (source / "annual_field_metrics.csv").open(newline="") as stream:
        saved_annual = {(int(r["year"]), r["field_id"], r["method"]): r for r in csv.DictReader(stream)}
    _, masks = read_fields(source / "fields.gpkg")
    shutil.copyfile(source / "fields.gpkg", output / "fields.gpkg")
    (output / "sheets").mkdir()
    all_dates, all_years = [], []
    for year in report["test_years"]:
        cases = sorted((c for c in report["cases"] if int(c["date"][:4]) == year), key=lambda c: c["date"])
        views, date_rows = {}, []
        for case in cases:
            day = case["date"]
            src = source / "dates" / day
            dst = output / "dates" / day
            dst.mkdir(parents=True)
            paths = {name: dst / f"{name}.tif" for name in LAYERS}
            for name, target in paths.items():
                shutil.copyfile(src / target.name, target)
            images = [read_band(paths[name]) for name in LAYERS[:3]]
            common = read_band(paths["score_mask"]) == 1
            date_rows.extend(paired_scores(day, images, masks, common, metrics))
            views[day] = (images, common)
        annual = annual_scores(date_rows, masks)
        for row in annual:
            for method in METHODS:
                earlier = saved_annual[year, row["field_id"], method]
                rmse = row[f"{method}_rmse"]
                expected = earlier["pixel_rmse"]
                matches_rmse = (not expected and rmse is None) or (
                    expected and rmse is not None and np.isclose(rmse, float(expected), atol=1e-7, rtol=0)
                )
                if int(earlier["scored_pixel_dates"]) != row["scored_pixel_dates"] or not matches_rmse:
                    raise ValueError(f"Annual RMSE changed for {year} {row['field_id']} {method}")
        draw_sheet(output / "sheets" / f"{year}.png", year, cases, views,
                   {(r["date"], r["field_id"]): r for r in date_rows}, annual, masks)
        all_dates.extend(date_rows)
        all_years.extend(annual)
        print(f"{year}: exported {len(cases)} acquisition comparisons", flush=True)
    write_csv(output / "rmse_by_year_and_field.csv", all_years)
    write_csv(output / "rmse_by_date_and_field.csv", all_dates)
    metadata = {key: report[key] for key in ("test_years", "test_dates", "fields", "cases")}
    metadata["ndvi_limits"] = NDVI_RANGE
    metadata["verification"] = {"per_date_method_scores_checked": len(all_dates) * len(METHODS),
                                "annual_method_scores_checked": len(all_years) * len(METHODS),
                                "rmse_agrees_with_source_atol": 1e-7}
    (output / "comparison.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "README.txt").write_text(
        "CLAYTON FIELDS | ORIGINAL, RIDGE AND BOOSTING | 2005–2026\n\n"
        "Open matched_annual_comparison.qgz in QGIS. Project > Layouts contains one comparison sheet for each year. "
        "The sheets also open independently as PNGs. The Layers panel has date groups for full-grid GeoTIFF review. "
        "Every row uses the same acquisition date across all method columns.\n\n"
        "The original is the withheld, QA-screened same-date Landsat NDVI. The original two-band NIR and Red "
        "reflectance is included. The GeoTIFFs retain their full coverage on the study grid. The sheets show "
        "the common scored pixels inside each field for all columns. Gray marks areas outside that score mask. "
        "The maps use one fixed NDVI color scale.\n\n"
        "Per-date RMSE is sqrt(mean((restored NDVI - original NDVI)^2)) over the common score mask in each field. "
        "Annual RMSE pools the squared pixel errors and divides by the total number of scored pixel-date pairs "
        "before taking the square root. The original serves as the scoring reference. Both CSVs record paired "
        "coverage and fallback counts. Scores were recomputed from the delivered GeoTIFFs and checked against "
        "the original run.\n\n"
        "Dates without a qualifying independent reference use temporal fallback for both models. "
        "Both 2012 dates have partial original observations and use temporal fallback. "
        "These scores apply to the scored portions of the candidate field footprints.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HOLDOUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".annual_sheets_", dir=args.output.parent) as temp:
        staging = Path(temp) / args.output.name
        staging.mkdir()
        export(args.source, staging)
        staging.rename(args.output)
