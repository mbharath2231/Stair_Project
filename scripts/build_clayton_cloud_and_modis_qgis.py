#!/usr/bin/env python3
"""Open the 2026 validation GeoTIFFs and density figures in a portable QGIS project."""

import argparse
import json
from pathlib import Path
import sys

from qgis.PyQt.QtGui import QColor
from qgis.core import Qgis, QgsApplication, QgsPalettedRasterRenderer, QgsProject, QgsReferencedRectangle

from build_acquisition_holdout_qgis import add_field_boundaries, add_score_mask, save_verified
from build_field_qgis import picture_layout
from build_ndvi_timeseries_qgis import add_raster
from build_spring_review_qgis import ndvi_renderer
from build_watershed_qgis import diverging

TITLES = {
    "temporal": "Landsat temporal interpolation",
    "global": "Global spatial correction",
    "adaptive": "Adaptive spatial correction",
    "ridge": "Linear ridge",
    "boosting": "Neighborhood boosting",
    "stair_with_fallback": "STAIR with fallback",
    "fusion": "Strict two-pair STAIR fusion",
    "same_pairs_landsat": "Same-pair Landsat interpolation",
    "modis_only": "Same-day MODIS on 30 m grid",
}
GROUPS = {
    "partial_cloud": "Partial cloud | Observations retained outside mask",
    "missing_acquisition": "Missing acquisition | Operational STAIR",
    "two_pair_fusion": "Missing acquisition | Two-pair comparison",
}


def palette(layer, classes):
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, [
        QgsPalettedRasterRenderer.Class(code, QColor(color), label) for code, color, label in classes
    ]))


def build_date(project, group, folder, comparison, methods):
    def ndvi(file, title):
        layer = add_raster(project, group, folder / f"{file}.tif", title)
        layer.setRenderer(ndvi_renderer(layer, (-.2, 1)))
        return layer

    truth = ndvi("original_ndvi", "Original QA-clear Landsat NDVI")
    is_partial = comparison == "partial_cloud"
    prefix = "partial" if is_partial else "blank"
    if is_partial:
        ndvi("partial_input_ndvi", "Landsat after applying donor cloud and shadow")
        layer = add_raster(project, group, folder / "transplanted_qa.tif", "Transplanted Landsat QA mask")
        palette(layer, (
            (0, "transparent", "Outside transplanted mask"),
            (1, "#dd932c", "Cloud"),
            (2, "#6654a8", "Cloud shadow"),
        ))
    else:
        add_raster(project, group, folder / "blank_input_reflectance.tif", "Fully blank Landsat input")
    for method in methods:
        file = "modis_ndvi" if method == "modis_only" else f"{prefix}_{method}_ndvi"
        ndvi(file, TITLES[method])
    if not is_partial:
        layer = add_raster(project, group, folder / "stair_origin.tif", "Operational STAIR source per pixel")
        palette(layer, (
            (0, "transparent", "Unresolved"),
            (2, "#137e77", "Two-pair fusion"),
            (3, "#bb73bc", "One-pair fusion"),
            (4, "#bb7c31", "Landsat interpolation"),
        ))
    add_score_mask(project, group, folder / comparison / "score_mask.tif")
    for method in methods:
        layer = add_raster(project, group, folder / comparison / f"{method}_error.tif",
                           f"{TITLES[method]} | Signed NDVI error")
        layer.setRenderer(diverging(layer, .2))
    group.setIsMutuallyExclusive(True, 0)
    group.setExpanded(False)
    return truth.extent()


def build(directory):
    report = json.loads((directory / "run.json").read_text())
    project = QgsProject.instance()
    project.clear()
    project.setTitle("Clayton 2026 | Landsat cloud restoration and MODIS fusion validation")
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    add_field_boundaries(project, directory)
    comparisons = project.layerTreeRoot().addGroup("Validation | Select a comparison, date, and layer")
    for comparison, title in GROUPS.items():
        group = comparisons.addGroup(title)
        for case in report["cases"]:
            day = case["date"]
            date_label = f"{day} | QA shape from {case['mask_donor']}" if comparison == "partial_cloud" else day
            layers = group.addGroup(date_label)
            extent = build_date(project, layers, directory / "dates" / day, comparison,
                                report["comparison_methods"][comparison])
        group.setIsMutuallyExclusive(True, 0)
        group.setExpanded(comparison == "partial_cloud")
        picture_layout(project, directory, f"{comparison}_density.png", title, width=345, height=230)
    comparisons.setIsMutuallyExclusive(True, 0)
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(extent, project.crs()))
    save_verified(project, directory / "clayton_2026_validation.qgz", len(GROUPS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    app = QgsApplication([], False)
    app.initQgis()
    build(args.directory.resolve())
    QgsProject.instance().clear()
    app.exitQgis()
    sys.exit(0)
