#!/usr/bin/env python3
"""Build a portable field-level NDVI and cloud-recovery review in QGIS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from qgis.PyQt.QtCore import QSize
from qgis.PyQt.QtGui import QColor
from qgis.core import (
    Qgis, QgsApplication, QgsContrastEnhancement, QgsDateTimeRange, QgsFillSymbol,
    QgsLayoutExporter, QgsLayoutItemPicture, QgsLayoutPoint, QgsLayoutSize,
    QgsMultiBandColorRenderer, QgsPalettedRasterRenderer, QgsPalLayerSettings,
    QgsMapSettings, QgsMapRendererSequentialJob, QgsProject, QgsReferencedRectangle, QgsTextBufferSettings, QgsTextFormat,
    QgsVectorLayer, QgsVectorLayerSimpleLabeling,
)

from build_ndvi_timeseries_qgis import add_raster, date_range, label, layout_page, map_panel
from build_spring_review_qgis import ndvi_renderer
from build_watershed_qgis import diverging


def rgb_style(layer, maximum=.3):
    renderer = QgsMultiBandColorRenderer(layer.dataProvider(), 1, 2, 3)
    for band, setter in ((1, renderer.setRedContrastEnhancement),
                         (2, renderer.setGreenContrastEnhancement),
                         (3, renderer.setBlueContrastEnhancement)):
        enhancement = QgsContrastEnhancement(layer.dataProvider().dataType(band))
        enhancement.setContrastEnhancementAlgorithm(QgsContrastEnhancement.StretchToMinimumMaximum)
        enhancement.setMinimumValue(0)
        enhancement.setMaximumValue(maximum)
        setter(enhancement)
    layer.setRenderer(renderer)


def picture_layout(project, directory, path, name, width=320, height=225):
    layout = layout_page(project, name, width, height)
    picture = QgsLayoutItemPicture(layout)
    layout.addLayoutItem(picture)
    picture.attemptMove(QgsLayoutPoint(3, 3))
    picture.attemptResize(QgsLayoutSize(width - 6, height - 6))
    picture.setPicturePath(str(directory / path))
    return layout


def verify_rendered_band(layer, interval, band):
    """Compare temporal rendering to an explicit static band on the reopened project."""
    def render(current, temporal):
        settings = QgsMapSettings()
        settings.setLayers([current]); settings.setDestinationCrs(current.crs())
        settings.setExtent(current.extent()); settings.setOutputSize(QSize(150, 150))
        settings.setBackgroundColor(QColor("#e0e4e9"))
        settings.setIsTemporal(temporal)
        if temporal: settings.setTemporalRange(interval)
        job = QgsMapRendererSequentialJob(settings)
        job.start(); job.waitForFinished()
        return job.renderedImage()
    clone = layer.clone()
    clone.temporalProperties().setIsActive(False)
    clone.renderer().setInputBand(band)
    if render(layer, True) != render(clone, False):
        raise RuntimeError(f"Temporal rendering differs from static band {band}: {layer.name()}")


def build(directory):
    report = json.loads((directory / "run.json").read_text())
    geometry_label = report.get("geometry_label", "candidate field interiors")
    project = QgsProject.instance()
    project.clear()
    project.setTitle("Clayton candidate fields | 2025 Landsat NDVI and cloud recovery")
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    root = project.layerTreeRoot()
    overview = root.addGroup(f"START HERE | Review {geometry_label}")
    fields = QgsVectorLayer(str(directory / "candidate_fields.gpkg") + "|layername=fields", f"{geometry_label.capitalize()} | editable", "ogr")
    if not fields.isValid(): raise ValueError("Cannot load the candidate polygons")
    fields.renderer().setSymbol(QgsFillSymbol.createSimple({
        "color": "0,0,0,0", "outline_color": "255,238,67", "outline_width": ".7"}))
    settings = QgsPalLayerSettings()
    settings.fieldName = '"field_id" || \' | \' || "crop_label"'
    settings.isExpression = True
    text = QgsTextFormat()
    text.setSize(10); text.setColor(QColor("white"))
    buffer = QgsTextBufferSettings()
    buffer.setEnabled(True); buffer.setSize(1); buffer.setColor(QColor("#14212d"))
    text.setBuffer(buffer); settings.setFormat(text)
    fields.setLabeling(QgsVectorLayerSimpleLabeling(settings)); fields.setLabelsEnabled(True)
    project.addMapLayer(fields, False); overview.addLayer(fields)
    aerial_path = directory / "context/naip_2022_RGB_2m.tif"
    if aerial_path.exists():
        aerial = add_raster(project, overview, aerial_path, "2022 NAIP aerial | Boundary context only, not 2025")
        rgb_style(aerial, 255)
        aerial.setAbstract("USDA FPAC Business Center, Geospatial Enterprise Operations. "
                           "2022 aerial context for approximate boundary review; 2025 Landsat supplies the NDVI analysis.")
        overview.findLayer(aerial.id()).setItemVisibilityChecked(False)
    rgb = add_raster(project, overview, directory / "context/summer_sentinel2_RGB_10m.tif", "Summer 2025 Sentinel-2 RGB | Review context")
    rgb_style(rgb)
    crops = add_raster(project, overview, directory / "context/crop_classification_10m.tif", "2025 USDA CDL crop classes | 10 m")
    crops.setRenderer(QgsPalettedRasterRenderer(crops.dataProvider(), 1, [
        QgsPalettedRasterRenderer.Class(1, QColor("#f0c348"), "Corn"),
        QgsPalettedRasterRenderer.Class(5, QColor("#76a847"), "Soybeans"),
    ]))
    overview.findLayer(crops.id()).setItemVisibilityChecked(False)
    project.setCrs(rgb.crs())
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(rgb.extent(), project.crs()))

    ranges = {i: date_range(day) for i, day in enumerate(report["dates"], 1)}
    seasonal = root.addGroup("Natural clouds | Temporal Controller, select a field and method")
    temporal_layers = []
    for field in report["fields"]:
        fid = field["field_id"]
        group = seasonal.addGroup(f"{fid} | {field['crop_label']} | {field['geometry_area_ha']:.2f} ha | {field['pixels']} cells")
        for method, title in report["methods"].items():
            layer = add_raster(project, group, directory / f"natural/{fid}/{method}_NDVI_stack.tif", title)
            layer.setRenderer(ndvi_renderer(layer, (-.2, 1)))
            temporal = layer.temporalProperties()
            temporal.setMode(Qgis.RasterTemporalMode.FixedRangePerBand)
            temporal.setFixedRangePerBand(ranges); temporal.setIsActive(True)
            temporal_layers.append(layer)
        for method in ("ridge", "boosting"):
            layer = add_raster(project, group, directory / f"natural/{fid}/{method}_origin_stack.tif", f"{method} | Pixel origin")
            layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, [
                QgsPalettedRasterRenderer.Class(code, QColor(color), title) for code, color, title in (
                    (0, "#c23f3f", "Unresolved"), (1, "#c3c8cf", "Observed Landsat"),
                    (2, "#247f74", "Nominal learner"), (3, "#df9b39", "Ridge fallback"),
                    (4, "#9377b5", "Adaptive fallback"))]))
            temporal = layer.temporalProperties()
            temporal.setMode(Qgis.RasterTemporalMode.FixedRangePerBand)
            temporal.setFixedRangePerBand(ranges); temporal.setIsActive(True)
            temporal_layers.append(layer)
        group.setIsMutuallyExclusive(True, 5); group.setExpanded(False)
    seasonal.setItemVisibilityChecked(False)
    seasonal.setExpanded(False)
    project.timeSettings().setTemporalRange(QgsDateTimeRange(date_range("2025-03-01").begin(),
                                                           date_range("2025-10-31").end(), True, False))
    project.timeSettings().setTimeStep(1)
    project.timeSettings().setTimeStepUnit(Qgis.TemporalUnit.Days)

    natural_examples = root.addGroup("Natural cloud examples | Observed gaps and filled NDVI")
    for fid, day in report.get("natural_example_dates", {}).items():
        if day is None: continue
        group = natural_examples.addGroup(f"{fid} | {day} | Natural gaps have no same-day truth")
        for method in ("original", "adaptive", "ridge", "boosting"):
            layer = add_raster(project, group, directory / f"natural/{fid}/acquisitions/{day}/{method}_NDVI.tif",
                               report["methods"][method])
            layer.setRenderer(ndvi_renderer(layer, (-.2, 1)))
        group.setIsMutuallyExclusive(True, 0); group.setExpanded(False)
    natural_examples.setItemVisibilityChecked(False); natural_examples.setExpanded(False)

    examples = root.addGroup("Controlled cloud examples | Select a field/date; truth is withheld")
    chosen = {}
    for field in report["fields"]:
        fid = field["field_id"]
        cases = [case for case in report["cases"] if case["experiment"] == "controlled" and case["field_id"] == fid]
        july = [case for case in cases if "-07-" in case["date"]]
        if not cases: continue
        day = (july or cases)[0]["date"]
        chosen[fid] = day
        group = examples.addGroup(f"{fid} | {day} | Whole field plus 60 m hidden")
        for name, title in {"truth": "Withheld original truth", "masked": "Masked target", **{k:v for k,v in report["methods"].items() if k != "original"}}.items():
            layer = add_raster(project, group, directory / f"controlled/{fid}/{day}/{name}_NDVI.tif", title)
            layer.setRenderer(ndvi_renderer(layer, (-.2, 1)))
        for name in report["methods"]:
            if name == "original": continue
            layer = add_raster(project, group, directory / f"controlled/{fid}/{day}/{name}_error.tif", f"{name} | Signed NDVI error")
            layer.setRenderer(diverging(layer, .2))
        for name in ("score_mask", "hidden_mask"):
            layer = add_raster(project, group, directory / f"controlled/{fid}/{day}/{name}.tif", name.replace("_", " "))
            layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, [
                QgsPalettedRasterRenderer.Class(0, QColor("transparent"), "Outside"),
                QgsPalettedRasterRenderer.Class(1, QColor("#f0c348"), "Inside"),
            ]))
        group.setIsMutuallyExclusive(True, 0); group.setExpanded(False)
    examples.setItemVisibilityChecked(False); examples.setExpanded(False)

    layout = layout_page(project, "01 | Candidate field review", 300, 325)
    label(layout, f"Clayton | {geometry_label.capitalize()}, 2025", 8, 5, 285, size=16, bold=True, height=14)
    panel = map_panel(layout, project, rgb, rgb.extent(), 20, 27, 260)
    panel.setLayers([fields, rgb])
    note = ("Approximate cultivated boundaries; review road margins and excluded islands."
            if report.get("geometry_kind") == "digitized_fields" else "Yellow outlines are interior sampling plots for review.")
    label(layout, note, 8, 291, 285, size=10)
    sizes = " | ".join(f"{field['field_id']}: {field['geometry_area_ha']:.2f} ha" for field in report["fields"])
    label(layout, sizes + " | NDVI at 30 m", 8, 302, 285, size=10)
    export = QgsLayoutExporter.ImageExportSettings(); export.dpi = 160
    if QgsLayoutExporter(layout).exportToImage(str(directory / "review/QGIS_candidate_fields.png"), export) != QgsLayoutExporter.Success:
        raise RuntimeError("Failed to render the field overview")
    for field in report["fields"]:
        fid = field["field_id"]
        if (directory / f"review/{fid}_boundary_review.png").exists():
            picture_layout(project, directory, f"review/{fid}_boundary_review.png", f"{fid} | Boundary review", height=190)
        picture_layout(project, directory, f"review/{fid}_seasonal_ndvi.png", f"{fid} | Seasonal NDVI")
        if (directory / f"review/{fid}_natural_cloud_example.png").exists():
            picture_layout(project, directory, f"review/{fid}_natural_cloud_example.png", f"{fid} | Natural cloud maps", height=145)
        picture_layout(project, directory, f"review/{fid}_holdout_errors.png", f"{fid} | Controlled errors", height=265)
        if fid in chosen:
            picture_layout(project, directory, f"review/{fid}_controlled_example.png", f"{fid} | Controlled maps", height=130)
        for name in ("original", "adaptive", "ridge", "boosting"):
            for path in sorted((directory / "review").glob(f"{fid}_{name}_maps_*.png")):
                picture_layout(project, directory, path.relative_to(directory), f"{fid} | {name} | Map sheet {path.stem[-2:]}", height=240)
    target = directory / "field_comparison.qgz"
    if not project.write(str(target)): raise RuntimeError("Failed to save QGIS project")
    expected_layers, expected_layouts = len(project.mapLayers()), len(project.layoutManager().layouts())
    project.clear()
    if (not project.read(str(target)) or len(project.mapLayers()) != expected_layers
            or len(project.layoutManager().layouts()) != expected_layouts
            or not all(layer.isValid() for layer in project.mapLayers().values())):
        raise RuntimeError("The field QGIS project failed to reopen")
    checked, rendered = 0, 0
    for layer in project.mapLayers().values():
        temporal = layer.temporalProperties()
        if temporal.isActive():
            for band, interval in ranges.items():
                if temporal.bandForTemporalRange(layer, interval) != band:
                    raise RuntimeError(f"Temporal date mismatch: {layer.name()} {band}")
                checked += 1
            for band in (2, len(ranges) // 2, len(ranges)):
                verify_rendered_band(layer, ranges[band], band)
                rendered += 1
    verification = {"qgis_version": Qgis.QGIS_VERSION, "valid_layers": expected_layers,
                    "layouts": expected_layouts, "verified_temporal_band_dates": checked,
                    "temporal_renders_matched_static_bands": rendered,
                    "selected_controlled_examples": chosen, "project_reopened": True}
    (directory / "qgis_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(verification, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    app = QgsApplication([], True)
    app.initQgis()
    build(args.directory.resolve())
