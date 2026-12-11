#!/usr/bin/env python3
"""Build a portable QGIS project for the whole-acquisition Landsat holdout."""
import argparse
import json
from pathlib import Path

from qgis.PyQt.QtGui import QColor
from qgis.core import (
    Qgis, QgsApplication, QgsFillSymbol, QgsPalettedRasterRenderer, QgsPalLayerSettings,
    QgsProject, QgsReferencedRectangle, QgsTextBufferSettings, QgsTextFormat, QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)

from build_field_qgis import picture_layout
from build_ndvi_timeseries_qgis import add_raster
from build_spring_review_qgis import ndvi_renderer
from build_watershed_qgis import diverging


def add_field_boundaries(project, directory):
    fields = QgsVectorLayer(str(directory / "fields.gpkg") + "|layername=fields", "Clayton field boundaries", "ogr")
    if not fields.isValid():
        raise ValueError("The field boundaries could not be opened")
    fields.renderer().setSymbol(QgsFillSymbol.createSimple({
        "color": "0,0,0,0", "outline_color": "255,238,67", "outline_width": ".6"}))
    labels = QgsPalLayerSettings()
    labels.fieldName = "field_id"
    font = QgsTextFormat()
    font.setSize(11)
    font.setColor(QColor("white"))
    buffer = QgsTextBufferSettings()
    buffer.setEnabled(True)
    buffer.setColor(QColor("#192735"))
    buffer.setSize(1)
    font.setBuffer(buffer)
    labels.setFormat(font)
    fields.setLabeling(QgsVectorLayerSimpleLabeling(labels))
    fields.setLabelsEnabled(True)
    project.addMapLayer(fields)
    project.setCrs(fields.crs())


def add_score_mask(project, group, path):
    mask = add_raster(project, group, path, "Common scored pixels")
    mask.setRenderer(QgsPalettedRasterRenderer(mask.dataProvider(), 1, [
        QgsPalettedRasterRenderer.Class(0, QColor("transparent"), "Excluded"),
        QgsPalettedRasterRenderer.Class(1, QColor("#f1cf4b"), "Scored"),
    ]))


def add_cloud_mask(project, group, path, title="Original QA cloud and shadow"):
    if path.is_file():
        layer = add_raster(project, group, path, title)
        layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, [
            QgsPalettedRasterRenderer.Class(0, QColor("transparent"), "Other"),
            QgsPalettedRasterRenderer.Class(1, QColor("#eb9d3e"), "Cloud"),
            QgsPalettedRasterRenderer.Class(2, QColor("#906ab9"), "Shadow"),
        ]))


def add_status_raster(project, group, path, title, classes):
    layer = add_raster(project, group, path, title)
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, [
        QgsPalettedRasterRenderer.Class(int(code), QColor(color), label)
        for code, (label, color) in classes.items()
    ]))


def save_verified(project, target, expected_layouts):
    if not project.write(str(target)):
        raise RuntimeError(f"Could not save {target}")
    expected = len(project.mapLayers())
    project.clear()
    if not project.read(str(target)) or len(project.mapLayers()) != expected:
        raise RuntimeError(f"Could not reopen every layer in {target}")
    if not all(layer.isValid() for layer in project.mapLayers().values()):
        raise RuntimeError(f"A saved layer is invalid in {target}")
    layout_count = len(project.layoutManager().layouts())
    if layout_count != expected_layouts:
        raise RuntimeError(f"Some comparison layouts are missing in {target}")
    print(f"Reopened {expected} valid layers and {layout_count} layouts", flush=True)


def build(directory):
    report = json.loads((directory / "run.json").read_text())
    annual = "test_years" in report
    exact_three = report.get("dates_per_year") == 3
    days = report["test_dates"]
    partial = {case["date"] for case in report["cases"] if case.get("partial_truth")}
    clouds = {case["date"]: case for case in report["cases"] if "cloud_class" in case}
    project = QgsProject.instance()
    project.clear()
    span = days[0][:4] if days[0][:4] == days[-1][:4] else f"{days[0][:4]}–{days[-1][:4]}"
    project.setTitle(f"Clayton | Withheld Landsat acquisitions, {span}")
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    root = project.layerTreeRoot()
    add_field_boundaries(project, directory)

    dates = root.addGroup("Held-out acquisitions | Select a date and one layer")
    year_groups = {}
    if annual:
        for year in report["test_years"]:
            title = f"{year} | Partial reference" if any(day.startswith(str(year)) for day in partial) else str(year)
            year_groups[str(year)] = dates.addGroup(title)
        picture_layout(project, directory, "annual_comparison.png", "Annual RMSE and coverage", width=360, height=245)
        if exact_three:
            picture_layout(project, directory, "holdout_calendar.png", "Which Landsat dates were withheld",
                           width=360, height=250)
    methods = {
        "truth": "Withheld Landsat NDVI | Scoring reference",
        "dummy": "Blank Landsat target NDVI | NoData everywhere",
        "temporal": "Temporal interpolation",
        "global": "Global correction | Temporal fallback",
        "adaptive": "Adaptive correction | Temporal fallback",
        "ridge": "Refit linear ridge",
        "boosting": "Refit nonlinear neighborhood boosting",
    }
    for day in days:
        parent = year_groups[day[:4]] if annual else dates
        suffix = " | Partial observed truth" if day in partial else ""
        if day in clouds:
            case = clouds[day]
            suffix = f" | {case['cloud_shadow_fraction']:.1%} cloud/shadow ({case['cloud_class']})"
        group = parent.addGroup(day + suffix)
        base = directory / "dates" / day
        layers = {}
        for key, title in methods.items():
            if annual and not exact_three and key in {"global", "adaptive"}:
                continue
            layer = add_raster(project, group, base / f"{key}_NDVI.tif", title)
            layer.setRenderer(ndvi_renderer(layer, (-.2, 1)))
            layers[key] = layer
        for key in ("temporal", "ridge", "boosting"):
            error = add_raster(project, group, base / f"{key}_error.tif", f"{methods[key]} | Signed NDVI error")
            error.setRenderer(diverging(error, .2))
        if not annual:
            add_raster(project, group, base / "withheld_reflectance.tif", "Withheld NIR and Red reflectance")
            add_raster(project, group, base / "dummy_reflectance.tif", "Blank NIR and Red reflectance")
        add_score_mask(project, group, base / "score_mask.tif")
        add_cloud_mask(project, group, base / "withheld_cloud_shadow.tif")
        for key in ("ridge", "boosting"):
            origin = add_raster(project, group, base / f"{key}_origin.tif", f"{methods[key]} | Pixel origin")
            origin.setRenderer(QgsPalettedRasterRenderer(origin.dataProvider(), 1, [
                QgsPalettedRasterRenderer.Class(code, QColor(color), title) for code, color, title in (
                    (0, "#c23f3f", "Unresolved"),
                    (2, "#247f74", "Nominal learner"),
                    (3, "#df9b39", "Ridge fallback"),
                    (4, "#9377b5", "Adaptive fallback"),
                )]))
        if exact_three:
            reflectance = group.addGroup("Red and NIR reflectance")
            for stem, title in (
                ("withheld", "Withheld Landsat | Observed NIR and red"),
                ("dummy", "Blank model input | NIR and red"),
                ("temporal", "Temporal | Reconstructed NIR and red"),
                ("ridge", "Ridge | Reconstructed NIR and red"),
                ("boosting", "Boosting | Reconstructed NIR and red"),
            ):
                add_raster(project, reflectance, base / f"{stem}_reflectance.tif", title)
            reflectance.setIsMutuallyExclusive(True, -1)
            reflectance.setExpanded(False)
        group.setIsMutuallyExclusive(True, 0)
        group.setExpanded(False)
        extent = layers["truth"].extent()
        picture_layout(project, directory, f"comparison_{day}.png", f"{day} | Compare all fields", width=380, height=180)
    for group in year_groups.values():
        group.setIsMutuallyExclusive(True, 0)
        group.setExpanded(False)
    dates.setIsMutuallyExclusive(True, len(year_groups) - 1 if annual else 0)
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(extent, project.crs()))
    save_verified(project, directory / "acquisition_holdout.qgz", len(days) + annual + exact_three)


def build_tuned(directory):
    report = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    project = QgsProject.instance()
    project.clear()
    project.setTitle("Clayton | Current and tuned neighborhood boosting")
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    add_field_boundaries(project, directory)
    group = project.layerTreeRoot().addGroup("Held-out acquisitions")
    years = {str(year): group.addGroup(str(year)) for year in report["test_years"]}
    clouds = report.get("cloud_cohort", {}).get("dates", {})
    for day in report["tests"]:
        folder = directory / "dates" / day
        details = clouds.get(day)
        suffix = f" | {details['cloud_shadow_fraction']:.1%} ({details['cloud_class']})" if details else ""
        date_group = years[day[:4]].addGroup(day + suffix)
        for key, title in (
            ("truth", "Withheld observed Landsat"),
            ("temporal", "Temporal interpolation"),
            ("ridge", "Ridge"),
            ("boosting", "Current neighborhood boosting"),
            ("tuned", "Tuned neighborhood boosting"),
        ):
            layer = add_raster(project, date_group, folder / f"{key}_NDVI.tif", title)
            layer.setRenderer(ndvi_renderer(layer, (-.2, 1)))
        signed = add_raster(project, date_group, folder / "tuned_error.tif", "Tuned minus observed NDVI")
        signed.setRenderer(diverging(signed, .2))
        improvement = add_raster(project, date_group, folder / "absolute_error_improvement.tif",
                                 "Absolute error change | Positive favors tuning")
        improvement.setRenderer(diverging(improvement, .045, positive_blue=True))
        add_score_mask(project, date_group, folder / "score_mask.tif")
        add_cloud_mask(project, date_group, folder / "withheld_cloud_shadow.tif")
        date_group.setIsMutuallyExclusive(True, 0)
        date_group.setExpanded(False)
    for year in years.values():
        year.setIsMutuallyExclusive(True, 0)
        year.setExpanded(False)
    group.setIsMutuallyExclusive(True, 0)
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(layer.extent(), project.crs()))
    picture_layout(project, directory, "comparison_summary.png", "Pooled and paired date scores",
                   width=380, height=157)
    picture_layout(project, directory, "error_change_examples.png", "Paired error map examples",
                   width=380, height=224)
    if clouds:
        picture_layout(project, directory, "moderate_cloud_density.png", "Moderate-cloud NDVI and error densities",
                       width=380, height=155)
    save_verified(project, directory / "boosting_tuning.qgz", 3 if clouds else 2)


def build_matched(directory):
    report = json.loads((directory / "comparison.json").read_text())
    years = report["test_years"]
    project = QgsProject.instance()
    project.clear()
    project.setTitle(f"Clayton | Original, Ridge and Boosting | {years[0]}–{years[-1]}")
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    add_field_boundaries(project, directory)
    root = project.layerTreeRoot()
    dates = root.addGroup("Landsat dates | Select a year, date and layer")
    for year in years:
        cases = [case for case in report["cases"] if case["date"].startswith(str(year))]
        partial = any(case["partial_truth"] for case in cases)
        group = dates.addGroup(f"{year} | Partial observed reference" if partial else str(year))
        for case in cases:
            day = case["date"]
            suffix = " | Temporal fallback" if case["reference_date"] is None else ""
            subgroup = group.addGroup(day + suffix)
            base = directory / "dates" / day
            for key, label in (
                ("truth", "01 | Original Landsat NDVI"),
                ("ridge", "02 | Ridge regression fill"),
                ("boosting", "03 | Neighborhood boosting fill"),
            ):
                layer = add_raster(project, subgroup, base / f"{key}_NDVI.tif", label)
                layer.setRenderer(ndvi_renderer(layer, report["ndvi_limits"]))
                extent = layer.extent()
            add_score_mask(project, subgroup, base / "score_mask.tif")
            add_raster(project, subgroup, base / "withheld_reflectance.tif", "Original Landsat NIR and Red")
            subgroup.setIsMutuallyExclusive(True, 0)
            subgroup.setExpanded(False)
        group.setIsMutuallyExclusive(True, 0)
        group.setExpanded(False)
        picture_layout(project, directory, f"sheets/{year}.png", f"{year} | Original, Ridge, Boosting",
                       width=370, height=6 + 364 * (2.6 + 2.36 * len(cases)) / 16.5)
    dates.setIsMutuallyExclusive(True, len(years) - 1)
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(extent, project.crs()))
    save_verified(project, directory / "matched_annual_comparison.qgz", len(years))


def build_original_cloud_mask(directory):
    report = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    project = QgsProject.instance()
    project.clear()
    blend = "hybrid" in report["methods"]
    replay = report["comparison_type"] == "cloud footprint replay"
    recovered = report["comparison_type"] == "gap recovery clear chip"
    ndvi_boosting = report["comparison_type"] == "ndvi residual boosting"
    clear = report["comparison_type"] == "clear chip annual holdout" or recovered or ndvi_boosting
    titles = {"gap recovery clear chip": "Clayton | Completed Landsat holdouts",
              "clear chip annual holdout": "Clayton | Cloud-free Landsat holdouts",
              "ndvi residual boosting": "Clayton | Direct NDVI boosting benchmark",
              "cloud footprint replay": "Clayton | Cloud footprint replay and MODIS comparison"}
    default_title = ("Clayton | NDVI blend and base models" if blend else
                     "Clayton | Landsat reconstruction with the original cloud mask")
    title = titles.get(report["comparison_type"], default_title)
    project.setTitle(title)
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    add_field_boundaries(project, directory)
    days = project.layerTreeRoot().addGroup("Withheld Landsat acquisitions" if clear or replay else
                                           "Original cloud footprint by Landsat date")
    years = {str(year): days.addGroup(str(year)) for year in report["test_years"]}
    recovery_layouts = 0
    for case in report["cases"]:
        day = case["date"]
        folder = directory / "dates" / day
        if clear:
            title = f"{day} | {case['matched_pixels'] / case['chip_pixels']:.1%} of chip scored"
        else:
            title = day if replay else f"{day} | {case['cloud_shadow_fraction']:.1%} cloud and shadow"
        group = years[day[:4]].addGroup(title)
        for name, title in (
            ("original", "Original observed Landsat"),
            ("paired_original", "Observed NDVI in replay footprint" if replay else "Original on identical comparison pixels"),
            *report["methods"].items(),
        ):
            layer = add_raster(project, group, folder / f"{name}_NDVI.tif", title)
            layer.setRenderer(ndvi_renderer(layer, (-.2, 1)))
        if replay:
            add_cloud_mask(project, group, folder / "withheld_cloud_shadow.tif", "Union of three replayed QA footprints")
        else:
            add_cloud_mask(project, group, folder / "withheld_cloud_shadow.tif")
        add_score_mask(project, group, folder / "score_mask.tif")
        status_label = "Matched observations and estimates" if clear else "Cloud, shadow and available predictions"
        add_status_raster(project, group, folder / "comparison_support.tif", status_label, report["support_classes"])
        if recovered and (folder / "gap_recovery.png").is_file():
            before = add_raster(project, group, folder / "before_boosting_NDVI.tif", "Neighborhood boosting before recovery")
            before.setRenderer(ndvi_renderer(before, (-.2, 1)))
            add_status_raster(project, group, folder / "gap_cause.tif", "Cause of original prediction gaps",
                              report["gap_causes"])
            add_status_raster(project, group, folder / "gap_source.tif", "Source of recovered pixels", report["gap_sources"])
            add_raster(project, group, folder / "recovery_age_days.tif", "Oldest recovery observation age in days")
            picture_layout(project, folder, "gap_recovery.png", f"{day} | Before and after gap recovery",
                           width=340, height=135)
            recovery_layouts += 1
        group.setIsMutuallyExclusive(True, 0)
        group.setExpanded(False)
        layout = "Whole-chip reconstruction" if clear else ("Cloud replay" if replay else "Original cloud footprint")
        picture_layout(project, folder, "comparison.png", f"{day} | {layout}",
                       width=380, height=115)
    for year in years.values():
        year.setIsMutuallyExclusive(True, 0)
        year.setExpanded(False)
    days.setIsMutuallyExclusive(True, list(years).index("2024") if "2024" in years else 0)
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(layer.extent(), project.crs()))
    if blend:
        picture_layout(project, directory, "rmse_change_by_date.png", "Paired RMSE change by acquisition",
                       width=340, height=175)
    if ndvi_boosting:
        picture_layout(project, directory, "paired_date_rmse.png", "Paired change in individual NDVI RMSE",
                       width=340, height=183)
    if replay:
        donor_layers = project.layerTreeRoot().addGroup("Original Landsat QA masks used for replay")
        for donor in report["donors"]:
            day = donor["source_date"]
            label = f"{day} | {donor['field_cloud_shadow_fraction']:.1%} of field pixels"
            add_cloud_mask(project, donor_layers, directory / "donors" / f"{day}.tif", label)
        donor_layers.setItemVisibilityChecked(False)
        donor_layers.setExpanded(False)
        picture_layout(project, directory, "rmse_by_date.png", "MODIS and Landsat per-date RMSE",
                       width=340, height=175)
    names = {"gap recovery clear chip": "completed_holdout.qgz", "clear chip annual holdout": "clear_chip_holdout.qgz",
             "ndvi residual boosting": "ndvi_boosting_holdout.qgz",
             "cloud footprint replay": "cloud_replay_modis.qgz"}
    name = names.get(report["comparison_type"], "original_cloud_mask.qgz")
    save_verified(project, directory / name, len(report["cases"]) + blend + replay + recovery_layouts + ndvi_boosting)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    app = QgsApplication([], True)
    app.initQgis()
    directory = args.directory.resolve()
    manifest = directory / "run.json"
    report = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    if report.get("comparison_type") in ("original Landsat cloud footprint", "cloud footprint replay",
                                         "clear chip annual holdout", "gap recovery clear chip", "ndvi residual boosting"):
        build_original_cloud_mask(directory)
    elif (directory / "development.json").is_file():
        build_tuned(directory)
    elif (directory / "comparison.json").is_file():
        build_matched(directory)
    else:
        build(directory)
