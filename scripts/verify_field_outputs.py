#!/usr/bin/env python3
"""Check exported field NDVI, clear pixels, holdout masks and common scoring support."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import read_fields, window_for
from scripts.run_daily_ndvi import read_cache
from stair.ndvi import ndvi


def read(path):
    with rasterio.open(path) as source:
        values = source.read(1)
        return np.where(values == source.nodata, np.nan, values)


def verify(directory, cache):
    report = json.loads((directory / "run.json").read_text())
    _, images, _ = read_cache(cache, report["year"])
    _, masks = read_fields(directory / "candidate_fields.gpkg")
    checked = 0
    for fid, mask in masks.items():
        slices = window_for(mask).toslices()
        field = mask[slices]
        for day in report["dates"]:
            folder = directory / f"natural/{fid}/acquisitions/{day}"
            original = read(folder / "original_NDVI.tif")
            truth = ndvi(images[day])[0][slices]
            np.testing.assert_array_equal(original, truth)
            clear = np.isfinite(original)
            for method in list(report["methods"])[1:]:
                values = read(folder / f"{method}_NDVI.tif")
                np.testing.assert_array_equal(values[clear], original[clear])
                checked += 1
        for case in [row for row in report["cases"] if row["experiment"] == "controlled" and row["field_id"] == fid]:
            day = case["date"]
            folder = directory / f"controlled/{fid}/{day}"
            truth, observed = read(folder / "truth_NDVI.tif"), read(folder / "masked_NDVI.tif")
            hidden = read(folder / "hidden_mask.tif") == 1
            common = read(folder / "score_mask.tif") == 1
            assert hidden[field].all() and np.isnan(observed[hidden]).all()
            assert not (common & ~field).any()
            assert day not in case["temporal_dates"] and day != case["reference_date"]
            for method in list(report["methods"])[1:]:
                values, error = read(folder / f"{method}_NDVI.tif"), read(folder / f"{method}_error.tif")
                np.testing.assert_allclose(error[common], (values - truth)[common], atol=1.2e-7)
                assert np.isnan(error[~common]).all()
                clear = np.isfinite(observed)
                np.testing.assert_array_equal(values[clear], observed[clear])
                checked += 1
    with (directory / "controlled_holdout_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for row in rows:
        groups.setdefault((row["field_id"], row["date"]), []).append(row)
    for entries in groups.values():
        assert len({row["common_pixels"] for row in entries}) == 1
        assert len({bool(row["field_mean_error"]) for row in entries}) == 1
    result = {"checked_method_date_exports": checked, "observed_ndvi_exact": True,
              "clear_ndvi_preserved_exactly": True, "whole_field_and_buffer_hidden": True,
              "temporal_target_excluded": True, "reference_target_excluded": True,
              "errors_match_saved_values": True, "paired_field_mean_support": True}
    (directory / "raster_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/ndvi_inputs/march_october/clayton_2025.npz")
    args = parser.parse_args()
    verify(args.directory, args.cache)
