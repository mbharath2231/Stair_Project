#!/usr/bin/env python3
"""Prepare larger, manually digitized candidate field boundaries for the 2025 comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_ndvi_inputs import GRID


def download_aerial(path):
    import ee
    import requests
    from rasterio.io import MemoryFile

    ee.Initialize(project="stair-project-509517")
    region = ee.Geometry.Rectangle([727110, 4635570, 732120, 4640580], proj=GRID["crs"], geodesic=False)
    collection = (ee.ImageCollection("USDA/NAIP/DOQQ").filterBounds(region)
                  .filterDate("2022-01-01", "2023-01-01").sort("system:index"))
    scene_ids = collection.aggregate_array("system:id").getInfo()
    image = collection.mosaic().select(["R", "G", "B"])
    url = image.getDownloadURL({"crs": GRID["crs"], "crs_transform": [2, 0, 727110, 0, -2, 4640580],
                                "dimensions": [2505, 2505], "format": "GEO_TIFF"})
    response = requests.get(url, timeout=(30, 180)); response.raise_for_status()
    with MemoryFile(response.content) as memory, memory.open() as source:
        values, profile = source.read(), source.profile
    with rasterio.open(path, "w", **{**profile, "compress": "deflate", "predictor": 2}) as target:
        target.write(values); target.descriptions = ("Red", "Green", "Blue")
        target.update_tags(source="USDA/NAIP/DOQQ", dates="2022-08-23 and 2022-09-01",
                           purpose="Boundary review only; not a 2025 observation")
    path.with_suffix(".json").write_text(json.dumps({"source_ids": scene_ids, "year": 2022,
        "export_resolution_m": 2,
        "credit": "USDA Farm Production and Conservation – Business Center, Geospatial Enterprise Operations",
        "purpose": "Boundary review only; checked against 2025 Sentinel-2 context"}, indent=2) + "\n")


def prepare(args, output):
    definition = json.loads(args.definition.read_text())
    records, polygons = [], []
    with rasterio.open(args.context / "crop_classification_10m.tif") as source:
        cropland, transform = source.read(1), source.transform
    convert = lambda ring: [(727110 + 10 * col, 4640580 - 10 * row) for col, row in ring]
    for entry in definition["fields"]:
        polygon = Polygon(convert(entry["outer"]), [convert(hole) for hole in entry["holes"]])
        if not polygon.is_valid:
            raise ValueError(f"Invalid digitized polygon {entry['field_id']}")
        mask = rasterize([(polygon, 1)], out_shape=cropland.shape, transform=transform).astype(bool)
        classes, counts = np.unique(cropland[mask], return_counts=True)
        dominant = int(classes[np.argmax(counts)])
        label = {1: "Corn", 5: "Soybeans"}.get(dominant, f"CDL class {dominant}")
        record = {"field_id": entry["field_id"], "field_name": entry["field_name"],
                  "crop_label": label, "cdl_code": dominant, "cdl_year": 2025,
                  "cdl_dominant_fraction": float(counts.max() / counts.sum()),
                  "area_ha": polygon.area / 10000, "scope_label": "candidate whole field",
                  "selection": "manually digitized apparent cultivated boundary",
                  "boundary_review": "pending user review", "boundary_source_year": 2022}
        records.append(record); polygons.append(polygon)
    fields = gpd.GeoDataFrame(records, geometry=polygons, crs=GRID["crs"])
    fields.to_file(output / "candidate_fields.gpkg", layer="fields")
    fields.to_file(output / "candidate_fields.geojson", driver="GeoJSON")
    original = json.loads((args.context / "selection.json").read_text())
    for name in ("summer_sentinel2_RGB_10m.tif", "crop_classification_10m.tif"):
        shutil.copyfile(args.context / name, output / name)
    shutil.copyfile(args.aerial, output / "naip_2022_RGB_2m.tif")
    aerial = json.loads(args.aerial.with_suffix(".json").read_text())
    (output / "naip_2022_RGB_2m.json").write_text(json.dumps(aerial, indent=2) + "\n")
    report = {"year": 2025, "grid": GRID, "geometry_kind": "digitized_fields",
              "geometry_label": "candidate whole-field boundaries", "fields": records,
              "boundary_note": "Approximate cultivated extents traced from 2022 aerial imagery and checked against 2025 context; pending user review, not grower-confirmed or cadastral boundaries.",
              "boundary_sources": aerial, "crop_asset": original["crop_asset"],
              "sentinel_scene_ids": original["sentinel_scene_ids"],
              "definition": definition, "definition_sha256": hashlib.sha256(args.definition.read_bytes()).hexdigest(),
              "selection": "Visible roads, hedges, wooded margins and cultivated extents; defined before larger-field model evaluation",
              "exclusions": "Pond/tree islands in L02 are holes; adjacent fields across roads/hedges are separate.",
              "credit": aerial["credit"]}
    (output / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(fields.drop(columns="geometry").to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--definition", type=Path, default=ROOT / "config/fields/clayton_2025_boundaries.json")
    parser.add_argument("--context", type=Path, default=ROOT / "data/ndvi_inputs/field_selection_2025")
    parser.add_argument("--aerial", type=Path, default=ROOT / "data/ndvi_inputs/naip_clayton_2022_RGB_2m.tif")
    parser.add_argument("--output", type=Path, default=ROOT / "data/ndvi_inputs/field_boundaries_2025")
    args = parser.parse_args()
    if args.output.exists(): parser.error("Choose a fresh output directory")
    if not args.aerial.exists(): download_aerial(args.aerial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".boundaries_", dir=args.output.parent) as temporary:
        work = Path(temporary) / "boundaries"; work.mkdir()
        prepare(args, work); work.rename(args.output)
