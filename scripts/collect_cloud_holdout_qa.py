#!/usr/bin/env python3
"""Read original Landsat QA_PIXEL flags for candidate cloudy Clayton acquisitions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import sleep

import ee
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyse_field_timeseries import read_fields
from scripts.collect_ndvi_inputs import SPRING_FALL_CACHE
from scripts.export_stair_stages import download
from scripts.run_acquisition_holdout import DEFAULT_FIELDS
from scripts.run_daily_ndvi import read_cache
from stair.landsat_harmonization import mission, scene_sources
from stair.ndvi import ndvi

QA_CACHE = SPRING_FALL_CACHE.parent / "cloud_holdout_qa"


def qa_flags(scene):
    sensor = mission(scene)
    asset = scene[scene.index(sensor):]
    qa = ee.Image(f"LANDSAT/{sensor}/C02/T1_L2/{asset}").select("QA_PIXEL")
    nonfill = qa.bitwiseAnd(1).eq(0)
    cloud_bits = (1 << 1) | (1 << 3)
    if sensor in ("LC08", "LC09"):
        cloud_bits |= 1 << 2
    cloud = qa.bitwiseAnd(cloud_bits).neq(0).And(nonfill).rename("cloud")
    shadow = qa.bitwiseAnd(1 << 4).neq(0).And(nonfill).rename("shadow")
    return cloud.addBands(shadow).unmask(0)


def collect_year(year, cache, masks, output, already_cached=None):
    path = output / f"clayton_{year}_qa.npz"
    if path.is_file():
        return
    manifest, images, _ = read_cache(cache / f"clayton_{year}.npz", year)
    sources = scene_sources(manifest)
    dates = []
    recorded = set()
    if already_cached is not None:
        with np.load(already_cached / path.name, allow_pickle=False) as existing:
            recorded.update(existing["dates"].tolist())
    for day, image in images.items():
        if not f"{year}-03-01" <= day < f"{year}-11-01" or day in recorded:
            continue
        observed = np.isfinite(ndvi(image)[0])
        clear = [observed[mask].mean() for mask in masks.values()]
        if already_cached is not None:
            # Only acquisitions capable of reaching 20% cloud while retaining some truth in each field.
            if min(clear) > 0 and (~np.isfinite(image).all(axis=0)).mean() >= .20:
                dates.append(day)
        elif min(clear) >= .25 and observed.mean() < .9999:
            dates.append(day)
    if not dates:
        print(f"{year}: no additional candidate dates", flush=True)
        return
    stacks = []
    for offset in range(0, len(dates), 30):
        batch = dates[offset:offset + 30]
        stack = ee.Image.cat([ee.ImageCollection.fromImages([qa_flags(scene) for scene in sources[day]]).max()
                              for day in batch])
        for attempt in range(3):
            try:
                flags = download(stack)
                break
            except (ee.EEException, requests.RequestException, RuntimeError):
                if attempt == 2:
                    raise
                sleep(2 ** attempt)
        stacks.append((np.isfinite(flags) & (flags > 0)).reshape(len(batch), 2, *observed.shape))
    with TemporaryDirectory(dir=output) as temporary:
        target = Path(temporary) / path.name
        np.savez_compressed(target, dates=dates, flags=np.concatenate(stacks))
        target.replace(path)
    print(f"{year}: downloaded QA flags for {len(dates)} candidate dates", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SPRING_FALL_CACHE)
    parser.add_argument("--fields", type=Path, default=DEFAULT_FIELDS)
    parser.add_argument("--output", type=Path, default=QA_CACHE)
    parser.add_argument("--project", default="stair-project-509517")
    parser.add_argument("--already-cached", type=Path, help="Fetch potential moderate-cloud dates absent from this QA cache")
    parser.add_argument("--years", nargs="+", type=int, default=range(2005, 2027))
    args = parser.parse_args()
    if args.already_cached is not None and args.already_cached.resolve() == args.output.resolve():
        parser.error("Use a separate output directory for supplemental QA")
    _, masks = read_fields(args.fields)
    args.output.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=args.project)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda year: collect_year(year, args.cache, masks, args.output, args.already_cached), args.years))
