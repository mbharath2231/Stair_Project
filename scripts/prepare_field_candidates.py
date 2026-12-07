#!/usr/bin/env python3
"""Select reviewable crop-field interiors from CDL without using model errors."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import ee
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.io import MemoryFile
import requests
from scipy.ndimage import binary_erosion, distance_transform_edt
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_ndvi_inputs import GRID

CROPS = {1: "Corn", 5: "Soybeans"}


def select_interiors(cropland, *, side=7, margin=1, separation=700):
    """Use crop homogeneity, interior distance and separation to choose three plots."""
    if cropland.shape != (501, 501) or side < 1 or side % 2 == 0:
        raise ValueError("Use the 501 by 501 crop grid and a positive odd plot width")
    blocks = cropland.reshape(167, 3, 167, 3).transpose(0, 2, 1, 3)
    candidates = []
    for code in CROPS:
        pure = (blocks == code).all(axis=(2, 3))
        usable = binary_erosion(pure, structure=np.ones((side + 2 * margin,) * 2))
        distance = distance_transform_edt(pure)
        candidates.extend((int(row), int(col), code, float(distance[row, col]))
                          for row, col in np.argwhere(usable))
    chosen = []
    for wanted in (1, 5, None):
        pool = [entry for entry in candidates if wanted is None or entry[2] == wanted]
        pool = [entry for entry in pool if all(
            np.hypot(entry[0] - old[0], entry[1] - old[1]) * 30 >= separation for old in chosen)]
        if not pool:
            raise ValueError("The crop map has too few separated homogeneous interiors for these settings")
        if wanted is None:
            selected = max(pool, key=lambda entry: (
                min(np.hypot(entry[0] - old[0], entry[1] - old[1]) for old in chosen),
                entry[3], -entry[0], -entry[1]))
        else:
            selected = max(pool, key=lambda entry: (entry[3], -entry[0], -entry[1]))
        chosen.append(selected)
    return chosen


def download_context(image, path, bands):
    transform = [10, 0, GRID["transform"][2], 0, -10, GRID["transform"][5]]
    url = image.toFloat().unmask(-9999, sameFootprint=False).getDownloadURL({
        "crs": GRID["crs"], "crs_transform": transform, "dimensions": [501, 501], "format": "GEO_TIFF",
    })
    response = requests.get(url, timeout=(30, 180))
    response.raise_for_status()
    with MemoryFile(response.content) as memory, memory.open() as source:
        if source.shape != (501, 501) or source.crs.to_string() != GRID["crs"]:
            raise ValueError("Context data do not match the Clayton grid")
        values = source.read()
        profile = source.profile
    with rasterio.open(path, "w", **{**profile, "nodata": -9999, "compress": "deflate", "predictor": 3}) as target:
        target.write(values)
        target.descriptions = tuple(bands)
    return values


def prepare(output, year, side):
    x, y = GRID["transform"][2], GRID["transform"][5]
    region = ee.Geometry.Rectangle([x, y - 5010, x + 5010, y], proj=GRID["crs"], geodesic=False)
    crop_asset = f"USDA/NASS/CDL/{year}"
    cropland = download_context(ee.Image(crop_asset).select("cropland"), output / "crop_classification_10m.tif", ["cropland"])[0]
    candidates = select_interiors(cropland, side=side)
    records, geometries = [], []
    half = side // 2
    for index, (row, col, code, distance) in enumerate(candidates, 1):
        top, left = row - half, col - half
        geometries.append(box(x + left * 30, y - (top + side) * 30,
                              x + (left + side) * 30, y - top * 30))
        records.append({"field_id": f"F{index:02d}", "crop_label": CROPS[code], "cdl_code": code,
                        "cdl_year": year, "row": row, "col": col, "side_pixels": side,
                        "area_ha": side ** 2 * 900 / 10000,
                        "selection": "candidate field interior", "boundary_review": "pending"})
    fields = gpd.GeoDataFrame(records, geometry=geometries, crs=GRID["crs"])
    fields.to_file(output / "candidate_fields.gpkg", layer="fields")

    collection = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region)
                  .filterDate(f"{year}-06-01", f"{year}-09-01")
                  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)))
    scene_ids = collection.aggregate_array("system:id").getInfo()
    if not scene_ids:
        raise ValueError("No summer Sentinel-2 images are available for field review")

    def prepare_rgb(image):
        scl = image.select("SCL")
        clear = scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.lt(8))
        return image.select(["B4", "B3", "B2"]).updateMask(clear).multiply(0.0001)

    download_context(collection.map(prepare_rgb).median(), output / "summer_sentinel2_RGB_10m.tif",
                     ["Red", "Green", "Blue"])
    report = {
        "year": year, "grid": GRID, "crop_asset": crop_asset,
        "crop_projection": ee.Image(crop_asset).select("cropland").projection().getInfo(),
        "context": "Cloud-screened Sentinel-2 June–August median for boundary review",
        "sentinel_scene_ids": scene_ids, "side_pixels": side, "fields": records,
        "selection": "CDL homogeneity, crop-interior distance and geographic separation, before model prediction",
        "geometry_status": "Candidate interior sampling polygons for user review",
    }
    (output / "selection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(fields.drop(columns="geometry").to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--side", type=int, default=7)
    parser.add_argument("--output", type=Path, default=ROOT / "data/ndvi_inputs/field_selection_2025")
    parser.add_argument("--project", default=os.getenv("EE_PROJECT_ID", "stair-project-509517"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a fresh output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=args.project)
    with TemporaryDirectory(prefix=".field_selection_", dir=args.output.parent) as temporary:
        work = Path(temporary) / "selection"
        work.mkdir()
        prepare(work, args.year, args.side)
        work.replace(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
