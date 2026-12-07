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
    days = report["test_dates"]
    partial = {case["date"] for case in report["cases"] if case.get("partial_truth")}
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
        group = parent.addGroup(f"{day} | Partial observed truth" if day in partial else day)
        base = directory / "dates" / day
        layers = {}
        for key, title in methods.items():
            if annual and key in {"global", "adaptive"}:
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
        for key in ("ridge", "boosting"):
            origin = add_raster(project, group, base / f"{key}_origin.tif", f"{methods[key]} | Pixel origin")
            origin.setRenderer(QgsPalettedRasterRenderer(origin.dataProvider(), 1, [
                QgsPalettedRasterRenderer.Class(code, QColor(color), title) for code, color, title in (
                    (0, "#c23f3f", "Unresolved"),
                    (2, "#247f74", "Nominal learner"),
                    (3, "#df9b39", "Ridge fallback"),
                    (4, "#9377b5", "Adaptive fallback"),
                )]))
        group.setIsMutuallyExclusive(True, 0)
        group.setExpanded(False)
        extent = layers["truth"].extent()
        picture_layout(project, directory, f"comparison_{day}.png", f"{day} | Compare all fields", width=380, height=180)
    for group in year_groups.values():
        group.setIsMutuallyExclusive(True, 0)
        group.setExpanded(False)
    dates.setIsMutuallyExclusive(True, len(year_groups) - 1 if annual else 0)
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(extent, project.crs()))
    save_verified(project, directory / "acquisition_holdout.qgz", len(days) + annual)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    app = QgsApplication([], True)
    app.initQgis()
    directory = args.directory.resolve()
    (build_matched if (directory / "comparison.json").is_file() else build)(directory)
