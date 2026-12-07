#!/usr/bin/env python3
"""Compare saved linear/nonlinear cloud filling on fixed field polygons in 2025."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

from affine import Affine
import geopandas as gpd
from joblib import load
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely.geometry import box
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_ndvi_inputs import GRID
from scripts.compare_spatial_history import SEGMENT_SETTINGS
from scripts.export_ndvi_timeseries import write_csv, write_raster
from scripts.run_cloud_density_validation import choose_reference
from scripts.run_daily_ndvi import read_cache
from scripts.run_watershed_fusion import restore, validity
from stair.field_analysis import apply_gap_model, field_summary, hide_field, ndvi_preserving_observed
from stair.history_model import HistoryCorrection
from stair.ndvi import ndvi
from stair.spatial import segment_reference
from stair.temporal import interpolate_temporal_numpy

METHODS = {"original": "Original QA-clear Landsat", "temporal": "Temporal interpolation",
           "global": "Global correction", "adaptive": "Adaptive correction",
           "ridge": "Linear ridge", "boosting": "Nonlinear neighborhood boosting"}
COLORS = {"original": "#202b36", "temporal": "#7693b7", "global": "#b38849",
          "adaptive": "#8271b5", "ridge": "#157f78", "boosting": "#d15b2b"}
TRANSFORM = Affine(*GRID["transform"])
PROFILE = dict(driver="GTiff", dtype="float32", nodata=-9999, crs=GRID["crs"],
               transform=TRANSFORM, width=167, height=167, compress="deflate", predictor=3)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_fields(path):
    frame = gpd.read_file(path, layer="fields").to_crs(GRID["crs"])
    if "field_id" not in frame or frame.field_id.duplicated().any() or frame.empty:
        raise ValueError("The fields layer must have unique field_id values")
    chip = box(727110, 4640580 - 5010, 727110 + 5010, 4640580)
    masks = {}
    for row in frame.itertuples():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(row.field_id)):
            raise ValueError("Use letters, digits, hyphens or underscores for field IDs")
        if not row.geometry.is_valid or not chip.covers(row.geometry):
            raise ValueError(f"Invalid or out-of-grid field geometry: {row.field_id}")
        mask = rasterize([(row.geometry, 1)], out_shape=(167, 167), transform=TRANSFORM).astype(bool)
        if not mask.any() or any((mask & old).any() for old in masks.values()):
            raise ValueError("Fields must contain grid cells and have nonoverlapping raster footprints")
        masks[row.field_id] = mask
    return frame.sort_values("field_id"), masks


def window_for(mask, margin=10):
    y, x = np.where(mask)
    left, top = max(0, int(x.min()) - margin), max(0, int(y.min()) - margin)
    right, bottom = min(167, int(x.max()) + margin + 1), min(167, int(y.max()) + margin + 1)
    return Window(left, top, right - left, bottom - top)


def save_image(path, values, window, descriptions, **tags):
    path.parent.mkdir(parents=True, exist_ok=True)
    if values.ndim == 2:
        values = values[None]
    cropped = values[:, *window.toslices()]
    profile = PROFILE | {"height": int(window.height), "width": int(window.width),
                         "transform": rasterio.windows.transform(window, TRANSFORM)}
    write_raster(path, np.where(np.isfinite(cropped), cropped, -9999).astype("float32"),
                 profile, descriptions, **tags)


class Restorer:
    def __init__(self, images, ridge, nonlinear):
        self.images, self.ridge, self.nonlinear = images, ridge, nonlinear
        self.segments = {}

    def run(self, day, observed):
        target = date.fromisoformat(day)
        neighbors = {key: values for key, values in self.images.items()
                     if 0 < abs((date.fromisoformat(key) - target).days) <= 32}
        if day in neighbors:
            raise RuntimeError("The target date leaked into its temporal inputs")
        temporal = interpolate_temporal_numpy(np.stack(list(neighbors.values())), list(neighbors), day,
                                               observed, max_distance_days=32).filled
        try:
            ref_day, ref_fraction = choose_reference(self.images, day)
        except ValueError:
            ref_day, ref_fraction = None, None
        reference = self.images.get(ref_day)
        if ref_day is not None and ref_day not in self.segments:
            self.segments[ref_day] = segment_reference(reference, **SEGMENT_SETTINGS)
        global_fill, adaptive, spatial = restore(observed, temporal, reference,
                                                 segmentation=self.segments.get(ref_day))
        missing = ~validity(observed)
        ridge, linear_nominal = apply_gap_model(self.ridge, adaptive, reference, day, missing, adaptive)
        boosted, boost_nominal = apply_gap_model(self.nonlinear, adaptive, reference, day, missing, ridge)
        origin = {}
        for name, values, nominal in (("ridge", ridge, linear_nominal), ("boosting", boosted, boost_nominal)):
            flags = np.zeros(missing.shape, dtype=np.uint8)
            flags[~missing & np.isfinite(ndvi(values)[0])] = 1
            flags[missing & np.isfinite(ndvi(values)[0])] = 4
            if name == "boosting":
                flags[linear_nominal] = 3
            flags[nominal] = 2
            origin[name] = flags
        stages = dict(original=observed, temporal=temporal, global_=global_fill, adaptive=adaptive,
                      ridge=ridge, boosting=boosted)
        stages["global"] = stages.pop("global_")
        for values in stages.values():
            np.testing.assert_array_equal(values[:, ~missing], observed[:, ~missing])
        return {key: stages[key] for key in METHODS}, origin, {
            "reference_date": ref_day, "reference_clear_fraction": ref_fraction,
            "temporal_dates": list(neighbors), "spatial": spatial}


def error_scores(truth, restored, mask):
    errors = restored[mask] - truth[mask]
    if not errors.size:
        return {"n": 0, "rmse": None, "mae": None, "bias": None, "p95_absolute_error": None}
    return {"n": int(errors.size), "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "mae": float(np.mean(np.abs(errors))), "bias": float(errors.mean()),
            "p95_absolute_error": float(np.quantile(np.abs(errors), .95))}


def draw_overview(output, fields):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Polygon
    with rasterio.open(output / "context/summer_sentinel2_RGB_10m.tif") as source:
        rgb = source.read().transpose(1, 2, 0)
        extent = [source.bounds.left, source.bounds.right, source.bounds.bottom, source.bounds.top]
    rgb = np.clip(rgb / .3, 0, 1)
    fig, ax = plt.subplots(figsize=(9, 9), layout="constrained")
    ax.imshow(rgb, extent=extent)
    for row in fields.itertuples():
        parts = row.geometry.geoms if row.geometry.geom_type == "MultiPolygon" else [row.geometry]
        for part in parts:
            for ring in [part.exterior, *part.interiors]:
                ax.add_patch(Polygon(np.asarray(ring.coords), fill=False, edgecolor="#ffee43", linewidth=1.5))
        center = row.geometry.representative_point()
        ax.annotate(f"{row.field_id}  {getattr(row, 'crop_label', 'Crop field')}", (center.x, center.y),
                    xytext=(9, 11), textcoords="offset points", color="white", fontsize=10,
                    bbox=dict(facecolor="#14212d", alpha=.8, boxstyle="round,pad=.3"))
    selection = json.loads((output / "context/selection.json").read_text())
    geometry_label = selection.get("geometry_label", "candidate field interiors")
    ax.set(xlabel="UTM easting (m)", ylabel="UTM northing (m)",
           title=f"Clayton | {geometry_label.capitalize()} for QGIS review\n2025 summer Sentinel-2 context | Yellow outlines are analysis polygons")
    ax.ticklabel_format(useOffset=False, style="plain")
    fig.savefig(output / "review/field_candidates.png", dpi=170)
    plt.close(fig)


def draw_curves(output, fields, days, rows):
    from matplotlib import pyplot as plt, dates as mdates
    times = [date.fromisoformat(day) for day in days]
    for field in fields.itertuples():
        entries = [row for row in rows if row["field_id"] == field.field_id]
        fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(14, 9), sharex=True,
                                                gridspec_kw={"height_ratios": [3, 1, 1]}, layout="constrained")
        for name in ("original", "adaptive", "ridge", "boosting"):
            selected = [next(row for row in entries if row["date"] == day and row["method"] == name) for day in days]
            means = [row["fixed_mean"] if row["fixed_mean"] is not None else np.nan for row in selected]
            top.plot(times, means, "o-", ms=4 if name == "original" else 2.8, lw=1.4,
                     color=COLORS[name], label=METHODS[name], zorder=10 if name == "original" else 2)
            middle.plot(times, [100 * row["coverage"] for row in selected], ".-", color=COLORS[name], lw=1)
        top.set(ylabel="Mean field NDVI", ylim=(-.2, 1.0),
                title=f"{field.field_id} | {getattr(field, 'crop_label', 'Crop field')} | {getattr(field, 'scope_label', 'candidate interior')} | March–October 2025")
        top.legend(ncol=2, loc="upper left", fontsize=9)
        middle.set(ylabel="Valid field\narea (%)", ylim=(-5, 105))
        for name in ("ridge", "boosting"):
            selected = [next(row for row in entries if row["date"] == day and row["method"] == name) for day in days]
            bottom.plot(times, [100 * row["nominal_gap_pixels"] / row["field_pixels"] for row in selected],
                        ".-", color=COLORS[name], lw=1, label=METHODS[name])
        bottom.set(ylabel="Nominal model\nfill area (%)", ylim=(-5, 105))
        bottom.xaxis.set_major_locator(mdates.MonthLocator())
        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        bottom.set_xticks(times, minor=True)
        bottom.tick_params(axis="x", which="minor", length=3)
        bottom.set_xlabel("Every small tick is a Landsat acquisition; lines connect acquisition values")
        for ax in (top, middle, bottom):
            ax.grid(alpha=.2)
        fig.text(.01, -.02, "Primary means require every pixel in the fixed field. Gaps in curves indicate incomplete support. "
                 "Clear inputs are preserved; filled natural gaps have no same-day truth.", fontsize=9)
        fig.savefig(output / f"review/{field.field_id}_seasonal_ndvi.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def draw_boundary_reviews(output, fields):
    """Show each full outline, including excluded islands, on both dated contexts."""
    from matplotlib import pyplot as plt
    aerial = output / "context/naip_2022_RGB_2m.tif"
    if not aerial.exists(): return
    with rasterio.open(aerial) as source:
        aerial_values = source.read().transpose(1, 2, 0)
        extent = [source.bounds.left, source.bounds.right, source.bounds.bottom, source.bounds.top]
    with rasterio.open(output / "context/summer_sentinel2_RGB_10m.tif") as source:
        current_values = np.clip(source.read().transpose(1, 2, 0) / .3, 0, 1)
    for row in fields.itertuples():
        fig, axes = plt.subplots(1, 2, figsize=(13, 7), layout="constrained")
        left, bottom, right, top = row.geometry.bounds
        center = row.geometry.centroid
        half = max(right - left, top - bottom) * .6
        for ax, values, title in zip(axes, [aerial_values, current_values],
                                     ["2022 NAIP aerial | Boundary context", "2025 summer Sentinel-2 | Season context"]):
            ax.imshow(values, extent=extent)
            gpd.GeoSeries([row.geometry], crs=fields.crs).boundary.plot(ax=ax, color="#ffee43", linewidth=1.5)
            ax.set(xlim=(center.x - half, center.x + half), ylim=(center.y - half, center.y + half), title=title)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{row.field_id} | {getattr(row, 'field_name', 'Candidate field')} | {row.geometry.area / 10000:.2f} ha\n"
                     "Approximate cultivated boundary for review | Yellow holes exclude noncrop islands", fontsize=13)
        fig.text(.01, -.02, "Aerial credit: USDA FPAC Business Center, Geospatial Enterprise Operations. "
                 "The 2022 aerial image is used only to review boundaries; NDVI comes from 2025 Landsat.", fontsize=9)
        fig.savefig(output / f"review/{row.field_id}_boundary_review.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def natural_example_date(days, natural, mask):
    candidates = [day for day in days if "2025-06-01" <= day < "2025-09-01"
                  and np.isfinite(natural[day]["original"][mask]).mean() <= .5]
    return candidates[0] if candidates else None


def draw_natural_examples(output, fields, days, natural, masks):
    from matplotlib import pyplot as plt
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("#e0e4e9")
    selected = {}
    for row in fields.itertuples():
        fid = row.field_id; mask = masks[fid]
        day = natural_example_date(days, natural, mask)
        if day is None: continue
        selected[fid] = day
        slices = window_for(mask, margin=2).toslices()
        fig, axes = plt.subplots(1, 4, figsize=(14, 5), layout="constrained")
        for ax, name in zip(axes, ("original", "adaptive", "ridge", "boosting")):
            values = natural[day][name]
            image = ax.imshow(np.where(mask, values, np.nan)[slices], cmap=cmap, vmin=-.2, vmax=1, interpolation="nearest")
            stats = field_summary(values, mask)
            mean = f"{stats['fixed_mean']:.3f}" if stats["fixed_mean"] is not None else "incomplete"
            ax.set_title(f"{METHODS[name]}\nValid area {stats['coverage']:.0%} | Mean {mean}", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{fid} | Natural cloud/QA gap example | {day}\n"
                     "First June–August acquisition with at least 50% missing field NDVI; no same-day truth in the gaps")
        fig.colorbar(image, ax=list(axes), shrink=.65, label="NDVI")
        fig.savefig(output / f"review/{fid}_natural_cloud_example.png", dpi=170)
        plt.close(fig)
    return selected


def draw_montages(output, fields, days, natural, controlled, masks):
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e0e4e9")
    norm = Normalize(-.2, 1)
    for field in fields.itertuples():
        fid = field.field_id
        window = window_for(masks[fid], margin=2)
        slices = window.toslices()
        for name in ("original", "adaptive", "ridge", "boosting"):
            for start in range(0, len(days), 24):
                subset = days[start:start + 24]
                fig, axes = plt.subplots(int(np.ceil(len(subset) / 6)), 6, figsize=(13, 2.4 * np.ceil(len(subset) / 6)),
                                         squeeze=False, layout="constrained")
                for ax, day in zip(axes.ravel(), subset):
                    values = np.where(masks[fid], natural[day][name], np.nan)
                    image = ax.imshow(values[slices], cmap=cmap, norm=norm, interpolation="nearest")
                    valid = np.isfinite(values[masks[fid]]).mean()
                    ax.set_title(f"{day}\nValid {valid:.0%}", fontsize=9)
                    ax.set_xticks([]); ax.set_yticks([])
                for ax in axes.ravel()[len(subset):]:
                    ax.set_visible(False)
                fig.suptitle(f"{fid} | {METHODS[name]} | Actual Landsat acquisitions, 2025", fontsize=14)
                fig.colorbar(image, ax=list(axes.ravel()), shrink=.65, label="NDVI | Fixed scale −0.20 to 1.00")
                fig.savefig(output / f"review/{fid}_{name}_maps_{start // 24 + 1:02d}.png", dpi=160)
                plt.close(fig)
        if not controlled[fid]:
            continue
        # Choose the example by calendar order, before considering model scores.
        candidates = [d for d in controlled[fid] if "-07-" in d]
        day = (candidates or list(controlled[fid]))[0]
        example = controlled[fid][day]
        fig, axes = plt.subplots(2, 6, figsize=(17, 6), layout="constrained")
        names = ["truth", "temporal", "global", "adaptive", "ridge", "boosting"]
        for i, name in enumerate(names):
            values = np.where(masks[fid], example[name], np.nan)
            image = axes[0, i].imshow(values[slices], cmap=cmap, norm=norm, interpolation="nearest")
            axes[0, i].set_title("Withheld truth" if name == "truth" else METHODS[name], fontsize=9)
            if name == "truth":
                axes[1, i].imshow(np.where(masks[fid], 1., np.nan)[slices], cmap="Greys", vmin=0, vmax=1)
                axes[1, i].set_title("Entire field hidden\n+ 60 m buffer", fontsize=9)
            else:
                error = values - example["truth"]
                emap = plt.get_cmap("RdBu_r").copy(); emap.set_bad("#e0e4e9")
                error_image = axes[1, i].imshow(error[slices], cmap=emap, vmin=-.2, vmax=.2, interpolation="nearest")
                axes[1, i].set_title("Restored minus truth", fontsize=9)
        for ax in axes.ravel():
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{fid} | Whole-field cloud simulation | {day}")
        fig.colorbar(image, ax=list(axes[0]), shrink=.6, label="NDVI")
        fig.colorbar(error_image, ax=list(axes[1]), shrink=.6, label="NDVI error")
        fig.savefig(output / f"review/{fid}_controlled_example.png", dpi=170)
        plt.close(fig)


def draw_validation(output, fields, rows, samples):
    from matplotlib import pyplot as plt
    from matplotlib import dates as mdates
    for field in fields.itertuples():
        fid = field.field_id
        fig, axes = plt.subplots(3, 1, figsize=(13, 10), layout="constrained")
        for name in list(METHODS)[1:]:
            selected = [row for row in rows if row["field_id"] == fid and row["method"] == name]
            axes[0].plot([date.fromisoformat(row["date"]) for row in selected],
                         [row["field_mean_error"] for row in selected], ".-", color=COLORS[name], label=METHODS[name])
            data = samples[fid][name]
            if data:
                errors = np.concatenate(data)
                axes[1].hist(errors, bins=np.arange(-2.00001, 2.02001, .02), density=True,
                             histtype="step", color=COLORS[name], label=METHODS[name], linewidth=1.5)
            axes[2].plot([date.fromisoformat(row["date"]) for row in selected],
                         [100 * row["common_pixels"] / row["field_pixels"] for row in selected], ".-",
                         color=COLORS[name])
        axes[0].axhline(0, color="gray", lw=1)
        axes[0].set(ylabel="Field-mean NDVI error", title=f"{fid} | Controlled whole-field holdouts, 2025")
        axes[0].legend(ncol=3, fontsize=9)
        axes[0].xaxis.set_major_locator(mdates.MonthLocator()); axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        axes[1].axvline(0, color="gray", ls="--", lw=1)
        axes[1].set(xlabel="Restored minus withheld NDVI", ylabel="Probability density", xlim=(-.5, .5),
                    title="Paired pixel errors on common support | Bin width 0.02 | View shows −0.5 to +0.5")
        axes[2].set(ylabel="Common scored\nfield area (%)", ylim=(-5, 105), xlabel="Clear-field holdout dates")
        axes[2].xaxis.set_major_locator(mdates.MonthLocator()); axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        for ax in axes: ax.grid(alpha=.2)
        fig.savefig(output / f"review/{fid}_holdout_errors.png", dpi=170)
        plt.close(fig)


def run(args, output):
    import sklearn
    manifest, images, _ = read_cache(args.cache, args.year)
    days = [d for d in images if f"{args.year}-03-01" <= d < f"{args.year}-11-01"]
    fields, masks = read_fields(args.fields)
    selection = json.loads((args.context / "selection.json").read_text())
    geometry_label = selection.get("geometry_label", "candidate field interiors")
    boundary_note = selection.get("boundary_note", "Candidate interior sampling plots pending QGIS boundary review.")
    ridge = HistoryCorrection.load(args.models / "twenty_full_spatial_model.npz")
    metadata = json.loads((args.models / "run.json").read_text())
    if sklearn.__version__ != metadata["sklearn_version"]:
        raise ValueError(f"Load saved models with scikit-learn {metadata['sklearn_version']}")
    if ridge.input_source != "spatial" or max(ridge.training_dates) >= f"{args.year}-01-01":
        raise ValueError("Use a spatial model trained entirely before the test year")
    training = metadata["training"]["twenty_full"]["dates"]
    if sorted(training) != sorted(ridge.training_dates):
        raise ValueError("Linear and nonlinear training dates do not match")
    nonlinear = load(args.models / "twenty_full_spatial_boosting.joblib")
    if nonlinear.algorithm != "spatial_boosting":
        raise ValueError("Expected the previously selected neighborhood boosting model")
    restorer = Restorer(images, ridge, nonlinear)
    (output / "review").mkdir()
    (output / "context").mkdir()
    fields.to_file(output / "candidate_fields.gpkg", layer="fields")
    for source in args.context.iterdir():
        if source.suffix in (".json", ".tif"):
            shutil.copyfile(source, output / "context" / source.name)
    rows, case_rows, case_info, skipped = [], [], [], []
    natural, sources = {}, {}
    controlled = {fid: {} for fid in masks}
    samples = {fid: {key: [] for key in list(METHODS)[1:]} for fid in masks}
    for day in days:
        stages, origins, info = restorer.run(day, images[day])
        natural[day] = {name: ndvi_preserving_observed(values, stages["original"])[0] for name, values in stages.items()}
        sources[day] = origins
        case_info.append({"experiment": "natural", "date": day, **info})
        for fid, mask in masks.items():
            window = window_for(mask)
            for name, values in natural[day].items():
                summary = field_summary(values, mask)
                flags = origins.get(name, np.zeros(mask.shape, np.uint8))
                row = {"field_id": fid, "date": day, "method": name, **summary,
                       "original_valid_pixels": int(np.isfinite(natural[day]["original"][mask]).sum()),
                       "nominal_gap_pixels": int(((flags == 2) & mask).sum()),
                       "ridge_fallback_pixels": int(((flags == 3) & mask).sum()),
                       "adaptive_fallback_pixels": int(((flags == 4) & mask).sum()),
                       "reference_date": info["reference_date"],
                       "spatial_fallback": info["spatial"].get("fallback", "none")}
                rows.append(row)
                save_image(output / f"natural/{fid}/acquisitions/{day}/{name}_NDVI.tif", values, window,
                           [f"{day} {name} NDVI"], field_id=fid, date=day, method=METHODS[name], units="NDVI")
            truth = natural[day]["original"]
            if not np.isfinite(truth[mask]).all():
                skipped.append({"field_id": fid, "date": day, "reason": "field truth is not fully QA-clear and NDVI-valid"})
                continue
            observed, hidden = hide_field(images[day], mask, buffer=args.buffer)
            filled, flags, details = restorer.run(day, observed)
            estimates = {name: ndvi_preserving_observed(values, filled["original"])[0] for name, values in filled.items()}
            common = mask & np.logical_and.reduce([np.isfinite(estimates[name]) for name in METHODS if name != "original"])
            controlled[fid][day] = {"truth": truth, **estimates}
            entry = {"experiment": "controlled", "field_id": fid, "date": day,
                     "hidden_pixels": int(hidden.sum()), "field_pixels": int(mask.sum()),
                     "common_pixels": int(common.sum()), **details}
            case_info.append(entry)
            case_dir = output / f"controlled/{fid}/{day}"
            save_image(case_dir / "truth_NDVI.tif", truth, window, ["Withheld QA-clear original NDVI"])
            save_image(case_dir / "masked_NDVI.tif", estimates["original"], window, ["Whole field and buffer hidden"])
            save_image(case_dir / "score_mask.tif", common.astype(float), window, ["Common scoring support: 1 scored, 0 excluded"])
            save_image(case_dir / "hidden_mask.tif", hidden.astype(float), window, ["Field plus buffer withheld: 1 hidden"])
            for name in list(METHODS)[1:]:
                values = estimates[name]
                stats = error_scores(truth, values, common)
                strict = field_summary(values, mask)
                field_error = (strict["fixed_mean"] - float(truth[mask].mean()) if common[mask].all() else None)
                nominal = flags.get(name, np.zeros(mask.shape, np.uint8))
                case_rows.append({"field_id": fid, "date": day, "method": name,
                                  "field_pixels": int(mask.sum()), "common_pixels": int(common.sum()),
                                  "method_valid_pixels": int(np.isfinite(values[mask]).sum()),
                                  **stats, "truth_field_mean": float(truth[mask].mean()),
                                  "restored_field_mean": strict["fixed_mean"], "field_mean_error": field_error,
                                  "nominal_model_pixels": int(((nominal == 2) & mask).sum()),
                                  "ridge_fallback_pixels": int(((nominal == 3) & mask).sum()),
                                  "adaptive_fallback_pixels": int(((nominal == 4) & mask).sum()),
                                  "reference_date": details["reference_date"],
                                  "spatial_fallback": details["spatial"].get("fallback", "none")})
                if common.any(): samples[fid][name].append((values - truth)[common])
                save_image(case_dir / f"{name}_NDVI.tif", values, window, [f"{name} restored NDVI"])
                save_image(case_dir / f"{name}_error.tif", np.where(common, values - truth, np.nan), window,
                           [f"{name} restored minus withheld NDVI"], units="NDVI error")
        print(f"{day}: natural series and clear-field holdouts completed", flush=True)
    write_csv(output / "natural_field_timeseries.csv", rows)
    write_csv(output / "controlled_holdout_metrics.csv", case_rows)
    summary = []
    for fid, mask in masks.items():
        window = window_for(mask)
        save_image(output / f"natural/{fid}/field_mask.tif", mask.astype(float), window, ["Fixed field footprint"])
        for name in METHODS:
            values = np.stack([natural[day][name] for day in days])
            save_image(output / f"natural/{fid}/{name}_NDVI_stack.tif", values, window,
                       [f"{day} {name} NDVI" for day in days], acquisition_dates=json.dumps(days), units="NDVI")
        for name in ("ridge", "boosting"):
            values = np.stack([sources[day][name].astype(float) for day in days])
            save_image(output / f"natural/{fid}/{name}_origin_stack.tif", values, window,
                       [f"{day} prediction origin" for day in days],
                       codes="0 unresolved; 1 observed; 2 nominal model; 3 ridge fallback; 4 adaptive fallback")
        for name in list(METHODS)[1:]:
            selected = [row for row in case_rows if row["field_id"] == fid and row["method"] == name]
            errors = np.concatenate(samples[fid][name]) if samples[fid][name] else np.array([])
            mean_errors = np.array([row["field_mean_error"] for row in selected if row["field_mean_error"] is not None])
            summary.append({"field_id": fid, "method": name, "clear_field_holdout_dates": len(selected),
                            "common_pixel_dates": int(errors.size),
                            "common_coverage": errors.size / (len(selected) * mask.sum()) if selected else 0.,
                            "pixel_rmse": float(np.sqrt(np.mean(errors ** 2))) if errors.size else None,
                            "pixel_mae": float(np.mean(np.abs(errors))) if errors.size else None,
                            "pixel_bias": float(errors.mean()) if errors.size else None,
                            "complete_field_dates": len(mean_errors),
                            "field_mean_rmse": float(np.sqrt(np.mean(mean_errors ** 2))) if mean_errors.size else None,
                            "nominal_model_pixel_dates": sum(row["nominal_model_pixels"] for row in selected),
                            "ridge_fallback_pixel_dates": sum(row["ridge_fallback_pixels"] for row in selected),
                            "adaptive_fallback_pixel_dates": sum(row["adaptive_fallback_pixels"] for row in selected)})
    write_csv(output / "controlled_summary.csv", summary)
    findings = ["FIELD COMPARISON FINDINGS — CLAYTON 2025", "",
                boundary_note,
                f"All {len(days)} actual Landsat acquisition dates from March through October are included.",
                "The existing ridge and neighborhood boosting models use 325 training dates from 2005–2024.",
                "Clear-field observations are hidden with a 60 m buffer; errors are restored minus withheld NDVI.",
                "Pixel RMSE uses identical common support within each field/date for every method.",
                "Field-mean RMSE uses dates on which every method supports the entire field.", ""]
    for fid in masks:
        scores = {row["method"]: row for row in summary if row["field_id"] == fid}
        natural_rows = [row for row in rows if row["field_id"] == fid]
        observed_count = sum(row["fixed_mean"] is not None for row in natural_rows if row["method"] == "original")
        restored_count = sum(row["fixed_mean"] is not None for row in natural_rows if row["method"] == "boosting")
        incomplete = [f"{row['date']} ({row['valid_pixels']}/{row['field_pixels']} valid cells)"
                      for row in natural_rows if row["method"] == "boosting" and row["fixed_mean"] is None]
        findings.extend([f"{fid}", f"Fully observed field dates {observed_count}/{len(days)}; fully restored field dates {restored_count}/{len(days)}.",
                         "Incomplete restored dates: " + (", ".join(incomplete) if incomplete else "none"),
                         f"Clear-field mask tests {scores['ridge']['clear_field_holdout_dates']}; common scored pixel-dates {scores['ridge']['common_pixel_dates']}."])
        for name, score in scores.items():
            if score["pixel_rmse"] is not None:
                mean_rmse = f"{score['field_mean_rmse']:.5f}" if score["field_mean_rmse"] is not None else "unavailable"
                findings.append(f"{METHODS[name]}: pixel RMSE {score['pixel_rmse']:.5f}, MAE {score['pixel_mae']:.5f}, "
                                f"bias {score['pixel_bias']:+.5f}; field-mean RMSE {mean_rmse} "
                                f"on {score['complete_field_dates']} common complete dates.")
        if scores["ridge"]["pixel_rmse"]:
            improvement = 100 * (1 - scores["boosting"]["pixel_rmse"] / scores["ridge"]["pixel_rmse"])
            winner = min((name for name in scores if scores[name]["pixel_rmse"] is not None), key=lambda name: scores[name]["pixel_rmse"])
            findings.extend([f"Boosting pixel RMSE is {improvement:.1f}% below ridge. Lowest pixel RMSE among all methods: {METHODS[winner]}.", ""])
    findings.extend(["The first acquisition (March 8) lacks full two-sided temporal support; remaining missing cells stay NoData.",
                     "The natural cloud-filled curves do not measure accuracy by themselves, because their same-day truth is unavailable.",
                     "The masked-field comparison provides paired error evidence, relative to QA-clear Landsat observations.",
                     "These fields, one chip and one test season are exploratory evidence. Nearby dates and pixels are correlated.",
                     "The year was excluded from model fitting but was examined in previous project benchmarks; this is not a fresh external test set.",
                     "A yearly CDL crop label does not identify the crop present on every date or establish exact planting/harvest dates.",
                     "Natural series are retrospective and use future acquisitions. Cloud masks can also remove shadows, snow, saturation and invalid data."])
    (output / "FINDINGS.txt").write_text("\n".join(findings) + "\n")
    report = {"year": args.year, "grid": GRID, "methods": METHODS, "dates": days,
              "geometry_label": geometry_label, "geometry_kind": selection.get("geometry_kind", "field_interiors"),
              "boundary_note": boundary_note,
              "natural_example_dates": {fid: natural_example_date(days, natural, mask) for fid, mask in masks.items()},
              "fields": [{"field_id": row.field_id, "crop_label": getattr(row, "crop_label", "Crop field"),
                          "pixels": int(masks[row.field_id].sum()),
                          "raster_area_ha": float(masks[row.field_id].sum() * .09),
                          "geometry_area_ha": row.geometry.area / 10000} for row in fields.itertuples()],
              "training_dates": list(ridge.training_dates), "training_last_date": max(ridge.training_dates),
              "model_selection": "Previously selected fixed models; no fitting or tuning using 2025 field errors",
              "temporal_window_days_per_side": 32, "one_sided_carry": False,
              "reference_rule": "Nearest independent acquisition within 21 days with >=95% clear chip reflectance",
              "segmentation": SEGMENT_SETTINGS, "holdout_buffer_pixels": args.buffer,
              "summary": summary, "cases": case_info, "skipped_holdouts": skipped,
              "input_sha256": sha(args.cache), "fields_sha256": sha(args.fields),
              "models_sha256": {p.name: sha(p) for p in args.models.iterdir() if p.suffix in (".npz", ".joblib")},
              "model_source": json.loads((args.models / "provenance.json").read_text()),
              "input_metadata": manifest, "ndvi_display_limits": [-.2, 1.],
              "limitations": [boundary_note,
                              "Retrospective interpolation uses later as well as earlier acquisitions.",
                              "Natural cloud gaps have no same-day observed truth.",
                              "The field polygons in one chip and one held-out training year are exploratory evidence.",
                              "Cell centers define membership; 30 m edge cells can mix crop and adjacent cover.",
                              "Masks reproduce contiguous missing observations, not cloud radiative contamination.",
                              "No MODIS fusion is used in this Landsat-only experiment."]}
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    draw_overview(output, fields)
    draw_boundary_reviews(output, fields)
    draw_curves(output, fields, days, rows)
    draw_natural_examples(output, fields, days, natural, masks)
    draw_montages(output, fields, days, natural, controlled, masks)
    draw_validation(output, fields, case_rows, samples)
    (output / "README.txt").write_text(
        "CLAYTON FIELD-LEVEL LANDSAT NDVI — MARCH–OCTOBER 2025\n\n"
        f"Start with field_comparison.qgz in QGIS. review/field_candidates.png shows the {geometry_label}.\n"
        f"candidate_fields.gpkg is editable. {boundary_note}\n"
        "When supplied, 2022 NAIP aerial imagery is boundary context only and is not a 2025 crop observation.\n"
        "Crop labels are from USDA 2025 CDL. The Sentinel-2 summer median is boundary-review context only.\n\n"
        "NATURAL CLOUD TIME SERIES\n"
        "Every Landsat acquisition is included, even when the field is completely cloud-masked.\n"
        "Original means QA-screened observed surface reflectance, with clouds, shadows, cirrus, snow, fill and saturation excluded.\n"
        "NDVI is computed per pixel after reflectance scaling. NIR/red must be nonnegative with positive sum.\n"
        "No MODIS fusion or monthly compositing is used. All TIFFs share a 30 m UTM zone 16N grid.\n"
        "Primary seasonal means require 100% valid NDVI across the same fixed field cells.\n"
        "The CSV also gives available-pixel means as diagnostics; these can change their spatial sampling.\n"
        "Natural missing pixels are restored through temporal, global and adaptive STAIR stages, then saved ridge or boosting models.\n"
        "Clear target observations are preserved exactly. The learner only modifies missing pixels.\n"
        "Temporal filling requires valid observations on both sides, each within 32 days. Unsupported gaps stay NoData.\n"
        "An independent >=95% clear reference within 21 days supports spatial and learned correction.\n"
        "If unavailable, correction retains the temporal/adaptive baseline and is flagged. Sparse spatial classes inherit global correction.\n"
        "Invalid or unavailable learned NDVI uses an explicit fallback: boosting -> ridge -> adaptive. See origin stacks and CSV counts.\n"
        "Origin codes: 0 unresolved; 1 observed; 2 nominal learner; 3 ridge fallback; 4 adaptive fallback.\n"
        "Each natural field folder contains acquisition-date NDVI TIFFs and temporal stacks, plus origin stacks.\n"
        "Each stack band is one actual acquisition date. QGIS Temporal Controller shows no raster on nonacquisition days.\n"
        "The surrounding raster window is context; CSV statistics use the candidate polygon cells only.\n\n"
        "CONTROLLED CLOUD RECOVERY\n"
        "For every date with fully valid field truth, hide the entire field plus a 60 m buffer before filling.\n"
        "The target acquisition is excluded from temporal inputs and from the independent reference.\n"
        "Target pixels outside the masked area can calibrate spatial offsets; hidden truth is used only for scoring.\n"
        "Saved ridge and neighborhood histogram gradient boosting models were trained on 325 acquisitions from 2005–2024.\n"
        "No model is retrained or selected using these field holdouts. Model hashes and provenance are in run.json.\n"
        "All five methods are scored on exactly the same finite pixels within each field/date. Coverage is reported separately.\n"
        "RMSE, MAE and bias use restored minus withheld NDVI. Field-mean errors require all methods to support the entire field on that date.\n"
        "controlled_summary.csv pools pixel errors within each field, with no averaging over the entire Clayton chip.\n"
        "Controlled example maps use the first eligible July date, without choosing by model error.\n"
        "Density plots use area-normalized histograms, fixed bin width 0.02 and common paired support.\n"
        "Natural cloud accuracy cannot be verified against missing same-day truth. The controlled experiment provides the accuracy evidence.\n\n"
        "INTERPRETATION AND REVIEW\n"
        "review/ includes each field's seasonal curves, acquisition map pages and controlled error plots.\n"
        "Rising and falling NDVI describes vegetation greenness. Crop identity and growth stages need field or crop-calendar confirmation.\n"
        "Cell centers inside each polygon define its fixed Landsat footprint. Edge cells may mix neighbouring cover.\n"
        "One chip, the selected fields and one test year do not establish general performance across regions and years.\n"
        "Review/edit the polygons in QGIS, save a new GPKG layer named fields, and rerun with --fields PATH and a fresh --output.\n"
        "Full source IDs, skipped cases, reference dates, fallback flags, model/input hashes and settings are in run.json.\n"
        "Models and input caches remain under data/ndvi_inputs; keep the exported package together for QGIS portability.\n"
        "Reproduce: crop_env/bin/python scripts/analyse_field_timeseries.py\n"
        "Build project: QT_QPA_PLATFORM=offscreen /Applications/QGIS.app/Contents/MacOS/python scripts/build_field_qgis.py OUTPUT_DIRECTORY\n"
        "Sources: https://www.nass.usda.gov/research-and-science/cropland/sars1a\n"
        "https://developers.google.com/earth-engine/datasets/catalog/USDA_NASS_CDL\n"
        "Aerial imagery: https://developers.google.com/earth-engine/datasets/catalog/USDA_NAIP_DOQQ\n"
        "Aerial credit: USDA Farm Production and Conservation – Business Center, Geospatial Enterprise Operations.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2025, choices=[2025])
    parser.add_argument("--cache", type=Path, default=ROOT / "data/ndvi_inputs/march_october/clayton_2025.npz")
    parser.add_argument("--models", type=Path, default=ROOT / "data/ndvi_inputs/field_models_2025")
    parser.add_argument("--context", type=Path, default=ROOT / "data/ndvi_inputs/field_boundaries_2025")
    parser.add_argument("--fields", type=Path, default=ROOT / "data/ndvi_inputs/field_boundaries_2025/candidate_fields.gpkg")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/field_validation/clayton_2025_large_fields")
    parser.add_argument("--buffer", type=int, default=2, choices=[2], help="60 m guard around withheld field")
    args = parser.parse_args()
    if args.output.exists(): parser.error("Choose a fresh output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fields_", dir=args.output.parent) as temporary:
        output = Path(temporary) / args.output.name
        output.mkdir()
        with threadpool_limits(limits=4):
            run(args, output)
        output.rename(args.output)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
