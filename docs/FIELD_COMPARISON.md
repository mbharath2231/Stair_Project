# Clayton field comparison, 2025

## Current review uses larger apparent whole fields

After reviewing the small interior squares, the user requested larger
fields. Open
`outputs/field_validation/clayton_2025_large_fields/field_comparison.qgz`.
The three candidate cultivated boundaries measure 48.195 ha (L01),
40.91025 ha (L02), and 13.93 ha (L03). Their dominant 2025 CDL labels are
soybeans, corn and soybeans. They are approximate manually digitized
boundaries pending review, not grower-confirmed or cadastral parcels.
Roads, wooded edges and noncrop islands guide the outlines. L02 excludes
two pond/tree islands. The original 4.41 ha square experiment is preserved.

The 2022 USDA NAIP aerial background helps identify boundaries and is
checked against the 2025 Sentinel-2 background. Its year is explicit in
the maps; it is never used as a 2025 NDVI observation or model predictor.
The [NAIP catalog](https://developers.google.com/earth-engine/datasets/catalog/USDA_NAIP_DOQQ)
describes the source. Credit: USDA Farm Production and Conservation –
Business Center, Geospatial Enterprise Operations.

Each field has its own fixed-footprint seasonal curve, all-acquisition
original/restored map sheets, natural cloud example, controlled cloud
simulation and error metrics. The June 4 natural example was selected
by missing-data coverage and calendar order, without reference to model
errors. The 86 controlled cases hide clear field observations plus a
60 m guard before filling. All models remain fixed from the 2005–2024
training archive. Original complete dates are 29/29/28; boosted complete
dates are 54/53/54 of 55 for L01/L02/L03. Unsupported cells stay NoData.

Global correction has the lowest pixel RMSE in L01, boosting in L02 and
temporal interpolation in L03. These rankings concern paired pixel
errors. Field-mean errors can rank the methods differently because
opposite pixel errors can cancel within a field. Neither the original
whole-chip benchmark nor the earlier small squares determine which
method works best for a larger field.

After preparing the observations, original context and saved models
described below, reproduce the current analysis with:

```sh
crop_env/bin/python scripts/prepare_field_boundaries.py
MPLBACKEND=Agg crop_env/bin/python scripts/analyse_field_timeseries.py
QT_QPA_PLATFORM=offscreen /Applications/QGIS.app/Contents/MacOS/python scripts/build_field_qgis.py outputs/field_validation/clayton_2025_large_fields
crop_env/bin/python scripts/verify_field_outputs.py outputs/field_validation/clayton_2025_large_fields
```

The preparation script downloads the public 2022 aerial image if its
cache is absent. The digitization vertices are versioned in
`config/fields/clayton_2025_boundaries.json`. Revise those vertices or
pass edited polygons with `--fields`; use a fresh `--output` directory.
The larger-field ZIP is `outputs/field_validation/clayton-2025-large-fields-qgis.zip`.
It extracts using repository-relative paths. The portable package is also in the [December 6 draft release](../outputs/README.md#clayton-field-validation-december-6).

## Earlier interior experiment

The first field experiment follows three candidate crop-field interiors
through every March–October 2025 Landsat acquisition. The learned methods
are the saved long-history ridge and neighborhood histogram gradient
boosting models trained through 2024. Temporal, global and adaptive STAIR
corrections provide the baselines. This evaluates Landsat cloud filling
before fusion.

## Review the local results

Open `outputs/field_validation/clayton_2025_fields/field_comparison.qgz`.
Start with the candidate interiors over the Sentinel-2 summer background.
The 2025 CDL classifications identify one corn and two soybean candidates.
Each square contains 49 Landsat cells, or 4.41 ha. These are editable
sampling interiors awaiting review, not verified full parcel boundaries.

In Project → Layouts, each field has a seasonal curve, controlled error
plots, a cloud simulation example, and numbered acquisition map sheets
for original, adaptive, linear and nonlinear NDVI. All NDVI maps share
the scale −0.20 to 1.00. Error maps show restored minus withheld NDVI,
with blue negative and orange positive.

For interactive date navigation, enable one field/method in the Natural
clouds group and enable QGIS Temporal Controller. Set the range to March
1–October 31, 2025, with a one-day step. Stack bands correspond to actual
acquisition dates, so nonacquisition days have no displayed raster.
The overview context is a separate layer group that can be disabled.
Use the Pixel origin layer to distinguish nominal model fills from
fallback estimates. Individual TIFFs for all dates are in `natural/`.

Each seasonal mean requires valid NDVI for every cell in the same field
footprint. `natural_field_timeseries.csv` gives those fixed means, coverage
and available-pixel means. The latter are diagnostics with varying
support. Original means are fully observed on 32/32/31 dates for
F01/F02/F03. Restored means are complete on 54 of 55 acquisitions for
each field. March 8 has insufficient temporal brackets.

`controlled/` hides the whole field and a 60 m buffer on each fully clear
field date. Withheld pixels cannot enter temporal inputs, reference
selection or spatial fitting. Allowed target cells outside the mask
provide spatial calibration. Temporal filling uses both sides within
32 days each; the independent reference is at least 95% clear over the
chip and within 21 days. Every method uses the same paired scoring
pixels. Field-mean RMSE also requires common full-field support.

The summary CSV reports per-field results and coverage. Boosting has
lower pixel RMSE than ridge on all three candidates. Adaptive correction
has the lowest pixel RMSE in F01 and F03, while temporal interpolation
does in F02. Model complexity does not guarantee improvement. Natural
cloud gaps have no same-day observed truth, so their curves alone do
not demonstrate accuracy. The controlled tests supply paired evidence
relative to QA-clear Landsat. These are exploratory results from one
chip and a year previously examined in project benchmarks.

## Reproduce or revise the fields

Use the existing Python environment and an authenticated Earth Engine
project. The saved nonlinear model requires scikit-learn 1.7.2.

1. Download `clayton-nonlinear-spatial.zip` from the
   [November 23 draft release](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-9230addca07727320612).
   Run `crop_env/bin/python scripts/install_field_models.py /path/to/clayton-nonlinear-spatial.zip`.
   The installer verifies the original archive hash before extracting the
   two models and training manifest. No retraining is performed.
2. Run `crop_env/bin/python scripts/collect_ndvi_inputs.py --start-year 2025 --end-year 2025 --march-october`.
   Existing caches are reused. Boundary observations are retained for
   interpolation; reports include March through October only.
3. Run `crop_env/bin/python scripts/prepare_field_candidates.py --year 2025`.
   It downloads 2025 CDL and cloud-screened summer Sentinel-2 review context.
   Selection uses crop homogeneity and geometry before model prediction.
4. Run `MPLBACKEND=Agg crop_env/bin/python scripts/analyse_field_timeseries.py --fields data/ndvi_inputs/field_selection_2025/candidate_fields.gpkg --context data/ndvi_inputs/field_selection_2025 --output outputs/field_validation/clayton_2025_fields`.
   Use a fresh `--output` directory. To revise the sampling areas, edit a
   copy of `candidate_fields.gpkg` in QGIS, preserving unique `field_id`
   values and the layer name `fields`, then pass its path with `--fields`.
   Statistics use raster cell centers inside each polygon. Save crop
   labels explicitly when editing the fields.
5. Run `QT_QPA_PLATFORM=offscreen /Applications/QGIS.app/Contents/MacOS/python scripts/build_field_qgis.py outputs/field_validation/clayton_2025_fields`.
   QGIS verifies layer validity, calendar-band mappings and temporal
   rendering after reopening the saved project.
6. Run `crop_env/bin/python scripts/verify_field_outputs.py outputs/field_validation/clayton_2025_fields`.
   This checks original NDVI against the cache, exact clear-pixel
   preservation, hidden interiors and buffers, target-date exclusions,
   exported errors and paired field-mean support.

Keep the package together when moving it. Generated outputs and source
caches are ignored by Git; the source scripts and this checkpoint can
travel through Git. A release handoff must separately upload the output
archive and needed caches/models. See the [December 6 draft release](../outputs/README.md#clayton-field-validation-december-6) for the output and input ZIPs.

The yearly crop classifications come from
[USDA NASS CDL](https://www.nass.usda.gov/research-and-science/cropland/sars1a)
through the [Earth Engine catalog](https://developers.google.com/earth-engine/datasets/catalog/USDA_NASS_CDL).
A yearly label does not establish which crop is present on every date
or determine planting and harvest dates.
