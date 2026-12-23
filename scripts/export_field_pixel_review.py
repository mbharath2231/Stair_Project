#!/usr/bin/env python3
"""Export observed and reconstructed Landsat NDVI for pixels and fixed fields."""

from __future__ import annotations

import argparse
from base64 import b64encode
import csv
import json
from pathlib import Path
import shutil
from statistics import mean
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import rasterio
from affine import Affine

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/field_validation/clayton_2025_large_fields"
ASSETS = Path(__file__).with_name("field_pixel_review")
METHODS = ("original", "adaptive", "ridge", "boosting")
ORIGINS = ("Unresolved", "Original observation", "Model estimate", "Ridge fallback", "Adaptive baseline fallback")


def read_stack(path, signature, expected, dates=None):
    with rasterio.open(path) as raster:
        if (raster.shape, raster.crs.to_string(), raster.transform) != signature or raster.count != expected:
            raise ValueError(f"Raster does not match the field grid and band count: {path}")
        if dates and [name.split(" ", 1)[0] for name in raster.descriptions] != dates:
            raise ValueError(f"Unexpected acquisition date order: {path}")
        return raster.read(masked=True).filled(np.nan)


def encode(values, dtype):
    return b64encode(values.astype(dtype).tobytes()).decode("ascii")


def cell_table(output, dates, field, locations, values, flags, adaptive_fallback):
    fid = field["field_id"]
    table = output / "values"
    with (table / f"{fid}_observed.csv").open("w", newline="") as observed_file, (
        table / f"{fid}_gap_estimates.csv"
    ).open("w", newline="") as fill_file:
        observed = csv.writer(observed_file)
        fills = csv.writer(fill_file)
        location_columns = ["date", "pixel_id", "easting_m", "northing_m"]
        observed.writerow(location_columns + ["original_ndvi"])
        fills.writerow(location_columns + [
            "adaptive_ndvi", "adaptive_source", "ridge_ndvi", "ridge_source", "boosting_ndvi", "boosting_source"
        ])
        for date_index, date in enumerate(dates):
            for pixel, (cell_id, x, y) in enumerate(locations):
                record = [date, cell_id, x, y]
                original = values["original"][date_index, pixel]
                if np.isfinite(original):
                    observed.writerow(record + [original])
                    continue
                observed.writerow(record + [""])
                estimates = []
                for method in METHODS[1:]:
                    value = values[method][date_index, pixel]
                    origin = ORIGINS[int(flags[method][date_index, pixel])] if method != "adaptive" else adaptive_fallback[date_index]
                    estimates.extend((value, origin) if np.isfinite(value) else ("", "Unresolved"))
                fills.writerow(record + estimates)


def field_mean_rows(dates, field, values, flags, adaptive_source):
    """Use the same full field for every mean and keep incomplete dates blank."""
    missing = ~np.isfinite(values["original"])
    valid = {method: np.isfinite(stack) for method, stack in values.items()}
    means = {method: stack.mean(axis=1, dtype=np.float64) for method, stack in values.items()}
    rows = []
    for i, date in enumerate(dates):
        row = {"field_id": field["field_id"], "date": date, "field_pixels": field["pixels"],
               "original_missing_pixels": int(missing[i].sum())}
        for method in METHODS:
            count = int(valid[method][i].sum())
            row[f"{method}_valid_pixels"] = count
            row[f"{method}_mean_ndvi"] = float(means[method][i]) if count == field["pixels"] else None
            if method == "adaptive":
                temporal = adaptive_source[i] == "Temporal fallback"
                row["adaptive_fallback_pixels"] = int((missing[i] & valid[method][i]).sum()) if temporal else 0
            if method in flags:
                row[f"{method}_fallback_pixels"] = int((flags[method][i] >= 3).sum())
        rows.append(row)
    return rows


def export_field(source, output, report, field, adaptive_fallback):
    dates = report["dates"]
    fid = field["field_id"]
    folder = source / "natural" / fid
    with rasterio.open(folder / "field_mask.tif") as raster:
        mask = raster.read(1) == 1
        transform = raster.transform
        signature = (raster.shape, raster.crs.to_string(), transform)
    rows, cols = np.where(mask)
    if len(rows) != field["pixels"] or not len(rows):
        raise ValueError(f"Field pixel count differs from the source report: {fid}")
    grid = Affine(*report["grid"]["transform"])
    r0, c0 = rasterio.transform.rowcol(grid, *rasterio.transform.xy(transform, 0, 0))
    if signature[1] != report["grid"]["crs"] or transform != grid * Affine.translation(c0, r0):
        raise ValueError(f"Field shifted relative to the source grid: {fid}")

    values = {method: read_stack(folder / f"{method}_NDVI_stack.tif", signature, len(dates), dates)[:, mask]
              for method in METHODS}
    flags = {method: read_stack(folder / f"{method}_origin_stack.tif", signature, len(dates), dates)[:, mask]
             for method in ("ridge", "boosting")}
    valid = np.isfinite(values["original"])
    for method in METHODS[1:]:
        np.testing.assert_array_equal(values[method][valid], values["original"][valid])
    for method, codes in flags.items():
        if not np.isin(codes, range(len(ORIGINS))).all():
            raise ValueError(f"Unexpected model origin code: {fid} {method}")
        np.testing.assert_array_equal(codes == 1, valid)
        np.testing.assert_array_equal(codes != 0, np.isfinite(values[method]))
    east, north = rasterio.transform.xy(transform, rows, cols)
    locations = [(f"{fid}-{r0 + row:03d}-{c0 + col:03d}", int(x), int(y))
                 for row, col, x, y in zip(rows, cols, east, north, strict=True)]
    center = int(np.argmin((rows - rows.mean()) ** 2 + (cols - cols.mean()) ** 2))

    cell_table(output, dates, field, locations, values, flags, adaptive_fallback)
    pixel_data = {
        "id": fid, "crop": field["crop_label"], "pixels": locations, "example_pixel": center,
        "example_date": report["natural_example_dates"][fid],
        "grid_shape": list(mask.shape),
        "cells": (rows * mask.shape[1] + cols).tolist(),
        "gap_dates": (~valid).any(axis=1).nonzero()[0].tolist(),
        "values": {name: encode(stack, "<f4") for name, stack in values.items()},
        "origins": {name: encode(stack, "u1") for name, stack in flags.items()},
    }
    return pixel_data, field_mean_rows(dates, field, values, flags, adaptive_fallback)


def export_holdouts(source, output, report):
    """Report paired errors from clear-field experiments separately from natural fills."""
    metrics = source / "controlled_holdout_metrics.csv"
    if not metrics.is_file():
        return {}
    cases = {(case["field_id"], case["date"]): case for case in report["cases"]
             if case["experiment"] == "controlled"}
    methods = METHODS[1:]
    paired = {key: {} for key in cases}
    with metrics.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        records = [row for row in reader if row["method"] in methods]
    for row in records:
        key = row["field_id"], row["date"]
        case = cases[key]
        method = row["method"]
        if (int(row["n"]) != case["common_pixels"] or int(row["common_pixels"]) != case["common_pixels"]
                or int(row["field_pixels"]) != case["field_pixels"] or method in paired[key]):
            raise ValueError(f"Controlled holdout scores differ from paired support: {key} {method}")
        paired[key][method] = {name: float(row[name]) if row[name] else None
                               for name in ("rmse", "mae", "field_mean_error")}
    with (output / "values" / "field_holdout_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)

    fields = {}
    for field in report["fields"]:
        field_id = field["field_id"]
        dates = []
        for key, case in sorted(cases.items()):
            if key[0] != field_id:
                continue
            if paired[key].keys() != set(methods):
                raise ValueError(f"Incomplete controlled holdout comparison: {key}")
            dates.append({"date": key[1], "field_pixels": case["field_pixels"],
                          "common_pixels": case["common_pixels"], "scores": paired[key]})
        complete = [row["scores"] for row in dates if row["common_pixels"] == row["field_pixels"]]
        summary = {}
        for method in methods:
            scores = [row[method] for row in complete]
            summary[method] = {
                "pixel_rmse": mean(s["rmse"] for s in scores) if scores else None,
                "pixel_mae": mean(s["mae"] for s in scores) if scores else None,
                "field_mean_rmse": mean(s["field_mean_error"] ** 2 for s in scores) ** .5 if scores else None,
            }
        fields[field_id] = {"case_rows": dates, "complete_dates": len(complete), "summary": summary}
    return fields


def export(source, output):
    report = json.loads((source / "run.json").read_text())
    natural = {row["date"]: row for row in report["cases"] if row["experiment"] == "natural"}
    adaptive_fallback = [
        "Temporal fallback" if natural[day]["spatial"].get("fallback") == "temporal" else "Adaptive baseline"
        for day in report["dates"]
    ]
    (output / "values").mkdir()
    exports = [export_field(source, output, report, field, adaptive_fallback) for field in report["fields"]]
    pixel_fields, mean_rows = zip(*exports, strict=True)
    payload = {
        "dates": report["dates"], "year": report["year"], "origins": ORIGINS, "adaptive_source": adaptive_fallback,
        "palette": [matplotlib.colors.to_hex(matplotlib.colormaps["viridis"](i / 255)) for i in range(256)],
        "fields": pixel_fields,
    }
    (output / "data.js").write_text("window.fieldPixelData = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    mean_payload = {
        "dates": report["dates"], "year": report["year"],
        "fields": [{"id": field["id"], "crop": field["crop"], "example_date": field["example_date"], "rows": rows}
                   for field, rows in zip(pixel_fields, mean_rows, strict=True)],
        "holdouts": export_holdouts(source, output, report),
    }
    (output / "field_means.js").write_text("window.fieldMeanData = " + json.dumps(mean_payload, allow_nan=False) + ";\n")
    with (output / "values" / "field_mean_ndvi.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(mean_rows[0][0]))
        writer.writeheader()
        writer.writerows(row for field in mean_rows for row in field)
    for path in ASSETS.iterdir():
        if path.suffix in {".html", ".css", ".js"}:
            shutil.copy2(path, output / path.name)
    for field in payload["fields"]:
        print(f"{field['id']}: {len(field['pixels'])} pixels × {len(payload['dates'])} dates, "
              f"{len(field['gap_dates'])} dates with gaps", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Existing Clayton field validation directory")
    parser.add_argument("--output", type=Path, default=SOURCE.with_name("clayton_2025_pixel_review"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "review"
        staging.mkdir()
        export(args.source, staging)
        staging.rename(args.output)


if __name__ == "__main__":
    main()
