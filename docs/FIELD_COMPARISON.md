# Clayton field comparison, 2025

## Three withheld acquisitions per year from 2005 through 2026

The strict annual comparison holds out exactly three March–October Landsat
acquisitions in each of 22 years. It removes all 66 dates before building the
training cases and before selecting temporal observations and spatial
references. Ridge and neighborhood boosting train on 282 remaining eligible
acquisitions with blank prediction inputs and 1,462,805 target pixel-dates.
The reconstruction uses observations on both sides of each target date.

Open `outputs/field_validation/clayton_2005_2026_three_dates_per_year/acquisition_holdout.qgz`.
The **Which Landsat dates were withheld** layout lists the three dates for
each year. Each date's **Compare all fields** layout shows the original
Landsat NDVI, the blank input, temporal, ridge and boosting reconstructions,
and signed errors at the same locations. The date groups also include
matched scoring masks, model and fallback flags, and two-band red and
near-infrared GeoTIFFs.

All five methods share 74,385 scored pixel-dates across the three fields.
Ridge and temporal have nearly identical pooled RMSE of 0.08206 and
0.08207. Boosting reaches 0.08269 and has the smallest absolute pooled
bias of 0.00018. Temporal interpolation has the lowest MAE at 0.05227.
Global and adaptive correction both use the temporal estimate for wholly
blank acquisitions. All three 2012 dates use partial Landsat reference.
See `holdout_dates.csv`, `pooled_date_metrics.csv`, and
`pooled_model_metrics.csv` for exact dates, scores, and coverage.

For a rerun, extract the historical Landsat cache and December 6 field
validation inputs from the [output index](../outputs/README.md). Run with
the project Python, then build the project with QGIS Python.

```sh
python scripts/run_annual_acquisition_holdout.py --exact-three --fields data/ndvi_inputs/field_boundaries_2025/candidate_fields.gpkg --output outputs/field_validation/clayton_three_dates_rerun
python scripts/build_acquisition_holdout_qgis.py outputs/field_validation/clayton_three_dates_rerun
```

### Tune neighborhood boosting for blank acquisitions

Run `python scripts/tune_blank_boosting.py` after completing the strict
annual holdout. Model selection tests four tree configurations and four
correction weights on three development dates each in 2010, 2017, 2021,
and 2025. Each fold fits only on earlier years and uses at most 1,200
training pixels per acquisition. The 66 final comparison dates are
excluded from all development fitting, development scoring, and
predictor inputs. The selected model is refit using the full original
eligible training pool.

Development RMSE selected 60 trees per band, at most nine leaves,
a minimum of 240 samples per leaf, L2 regularization of 8, and a
0.75 correction weight. On the same 74,385 withheld pixel-dates,
boosting RMSE improved from 0.08269 to 0.08196 and MAE from 0.05476
to 0.05334. The 95% paired year-block interval for tuned minus original
boosting RMSE was −0.00328 to +0.00138. Temporal interpolation retained
the lowest MAE at 0.05227.

Results are in `outputs/field_validation/clayton_blank_boosting_tuning/`.
Open `comparison_summary.png` for pooled and paired results and
`error_change_examples.png` for observed, current and tuned maps at the
largest and smallest gains among well-supported dates. Blue on the
change layer means tuning reduced absolute error. The QGIS builder
opens this folder with the same command structure as the annual holdout
and writes `boosting_tuning.qgz`. The development and test CSVs record
the full scores.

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

## Three cloudy Landsat holdouts per year

The [moderate-cloud QGIS review](../outputs/field_validation/clayton_2005_2026_moderate_cloud_holdout/acquisition_holdout.qgz)
contains 66 whole-acquisition reconstructions, three from March to
October in each year from 2005 to 2026. The selection uses original
Landsat QA flags and counts cloud and shadow over the entire Clayton
chip. The moderate range is 20–60%. Of the 66 dates, 61 meet that
definition. The 2005 and 2006 selections each include two lighter
dates. The 2020 selection includes one 60.2% date. The calendar and
date CSV identify these exceptions.

All 66 dates are excluded jointly from training and reconstruction
inputs. The ridge and neighborhood boosting fits use 348 eligible
training acquisitions and 1,863,168 training pixel-dates. Thirty of the
held-out dates appear in the older training manifest through 2024.
The entire cohort was barred from the new training pools. The target
image is blank at reconstruction time. The QA-clear part of the
original contributes the reference on a common scoring mask across
all methods. The original cloud and shadow layer supports a separate
coverage check. Compare the observed and reconstructed NDVI layers
on the shared color scale in QGIS. In Project → Layouts, open a
date-specific sheet to see the original, blank target, reconstructions,
and signed error. Red and near-infrared reflectance are also exported.

On 47,918 shared field pixel-dates in the moderate range, temporal
interpolation has RMSE 0.10131 and MAE 0.06640. Linear ridge has RMSE
0.10002 and MAE 0.06580. Neighborhood boosting has RMSE 0.10176 and
MAE 0.06823. Global and adaptive STAIR estimates coincide with the
temporal estimate because a blank target supplies no clear cells to
estimate the spatial correction. These are retrospective Landsat
reconstruction scores inside three Clayton field footprints.

The [model comparison in QGIS](../outputs/field_validation/clayton_2005_2026_moderate_cloud_holdout_tuned/boosting_tuning.qgz)
includes paired error maps and smooth probability density curves.
Forward development folds in 2010, 2017, 2021 and 2025 used other
blanked Landsat targets and selected the existing boosting settings.
The moderate-cloud evaluation gives tuned boosting the same pooled
scores to the reported precision. The year-block bootstrap 95%
interval for boosting minus ridge RMSE is approximately −0.0031 to
+0.0076. Ridge leads on the pooled scores. Individual dates can
favor either method. Compare June 6, 2017 with July 19, 2018 in the
paired error map layout.

Each method reconstructed 15,846 of the 16,774 field pixel-dates
flagged as cloud or shadow in the moderate cohort, or 94.5%. This
measures available predictions under actual clouds. Same-day Landsat
NDVI beneath those clouds is unobserved. The coverage table is
`original_cloud_coverage.csv` in the tuning output folder.

For a fresh run, use the existing Landsat cache and Landsat QA archive.
Supplement QA with `scripts/collect_cloud_holdout_qa.py --already-cached
data/ndvi_inputs/cloud_holdout_qa --output data/ndvi_inputs/moderate_cloud_supplemental_qa
--fields data/ndvi_inputs/field_boundaries_2025/candidate_fields.gpkg --years
2005 2006 2007 2009 2010 2012 2014 2016 2018 2019 2020 2021 2023`.
Run `scripts/run_annual_acquisition_holdout.py --moderate-cloud
--supplemental-qa data/ndvi_inputs/moderate_cloud_supplemental_qa
--fields data/ndvi_inputs/field_boundaries_2025/candidate_fields.gpkg`.
Run `scripts/build_acquisition_holdout_qgis.py` with the output folder
in a QGIS Python environment. The run manifest records the source
Landsat archive hashes, held-out dates and independent references.
Run `scripts/tune_blank_boosting.py --baseline <holdout-directory>
--output <tuning-directory>` to reproduce the tuning comparison.
Use the QGIS builder on the tuning directory to generate its project.

## Preserve the original Landsat cloud footprint

Open the [original-cloud-mask QGIS project](../outputs/field_validation/clayton_2005_2026_original_cloud_mask/original_cloud_mask.qgz).
Every acquisition has the original QA-clear NDVI, the original and
three reconstructions on identical comparison pixels, and the
unchanged cloud and shadow footprint. Cloud and shadow stay NoData
in every NDVI reconstruction in this review. The comparison support
layer separately marks visible pixels where a prediction is missing.
Layouts show the original and three reconstructions side by side
with NDVI RMSE in the three study fields.

The mask is applied to existing predictions after inference. The
original observation remains withheld from training and prediction.
NDVI RMSE is recomputed on QA-clear field pixels where all predictions
are available, which is the same scoring support as the preceding
test. Use `rmse_pooled.csv`, `rmse_by_date.csv`, and
`rmse_by_field_and_date.csv` for scores. The `mask_coverage.csv`
counts use the classes in the manifest and QGIS layer.

Reproduce the export with `scripts/review_cloud_mask_holdout.py`
and point `scripts/build_acquisition_holdout_qgis.py` at the output.
The export preserves the existing whole-acquisition split and records
the source manifest checksum.

## Blend ridge and neighborhood boosting

The [NDVI blend review](../outputs/field_validation/clayton_2005_2026_cloud_mask_hybrid/original_cloud_mask.qgz)
compares the base models and the blend on the same QA-clear Landsat
pixels for all 66 acquisitions. The output keeps the original cloud
footprint. Each date has a comparison layout. The paired RMSE change
layout and `rmse_by_date.csv` show individual acquisition results.

Run `scripts/evaluate_landsat_blend.py` followed by
`scripts/build_acquisition_holdout_qgis.py` on its output. The
calibrator uses 24 separate development acquisitions in eight years.
Each development base fit uses earlier years, with all 66 outer test
dates excluded throughout. Calibration constrains the weights to
be nonnegative and sum to one. The final blend uses 22.04% ridge
and 77.96% boosting NDVI. The two- and three-method candidates and
their development scores are recorded in `calibration.json`.

On the 66 held-out acquisitions, the blend has lower individual RMSE
than boosting on 34 dates, higher RMSE on 25, and ties on seven.
Mean paired RMSE change is −0.00105 versus boosting, with a year-block
bootstrap interval of approximately −0.00182 to −0.00035. The mean
change versus ridge is +0.00011. This comparison reuses the Clayton
benchmark that motivated the blend. A fresh test area or season would
measure how well its weights transfer.

## Replay measured cloud footprints on clear Landsat

The [cloud-replay QGIS project](../outputs/field_validation/clayton_cloud_replay_modis/cloud_replay_modis.qgz)
tests whether Landsat reconstruction is accurate inside cloud-shaped
gaps. It transfers three measured Landsat cloud and shadow footprints
from 2010-08-13, 2009-10-21 and 2016-07-12 to later Landsat acquisitions
with observed NDVI throughout the three study fields. The target
Landsat acquisition is entirely withheld. The masks define the scored
pixels. The per-acquisition comparison uses the union of all three
footprints and counts each pixel once. Individual-mask scores are
available in `rmse_by_footprint.csv`.

Ridge and boosting were refit on 2005–2020 observations. The baseline
retains the previous 22.04% ridge and 77.96% boosting weights. Ten
development acquisitions from 2021–2023 selected the MODIS adjustment
before scoring 12 withheld acquisitions from 2024–2026. The target
selection excludes the previous December 9 benchmark and calibration
dates and uses quality flags and season dates alone. No withheld
Landsat enters the temporal inputs or Landsat–MODIS anchor pairs.

On development, the chosen formulation gave 75% weight to the
Landsat–MODIS fusion NDVI estimate and 25% to the existing Landsat
blend on supported pixels. Other pixels retain the Landsat blend.
Within the replay masks, 6,044 of 12,623 scored field pixel-dates had
MODIS support. The adjusted model lowered individual RMSE on five
acquisitions, raised it on four and tied on three without usable MODIS.
Mean per-acquisition RMSE changed from 0.06759 to 0.06540. Removing
2025-07-22, the largest gain, changes the mean paired result to a
0.00014 increase. This pilot measures reconstruction on one chip
with known observations under transplanted cloud footprints.

Run `scripts/evaluate_cloud_replay_modis.py` with the December 9
holdout, tuning and blend outputs and the observation caches in place.
Run `scripts/build_acquisition_holdout_qgis.py` on the new output
directory. The QGIS project includes the original QA footprints, maps
for each target, matched scoring masks and a per-date RMSE plot.
The manifest records date exclusions, inputs and the locked calibration.

## Whole-chip reconstruction with clear Landsat references

The [clear-chip QGIS project](../outputs/field_validation/clayton_2005_2026_clear_chip_holdout/clear_chip_holdout.qgz)
compares temporal interpolation, ridge, neighborhood boosting and a
calibrated NDVI blend for three jointly withheld Landsat acquisitions
per year, 2005–2026. The observations of all 66 target dates were
excluded before the base fits used 280 eligible training acquisitions.
The blend used separate forward development folds to choose weights.
Every reconstructed layer displays its full available 30 m estimate.

Date selection prioritizes shared reconstruction support so all three
annual cases can be scored, then prioritizes fully observed Landsat
chips and observed pixel count. The original archive supplies 56
fully observed selected references. On 29 dates, all four methods
also cover the full chip. The other acquisitions remain in the
QGIS project with their observed and matched pixel counts. The 2012
reference coverage is partial on all three dates.

On the 29 complete chips, neighborhood boosting has the lowest
whole-chip RMSE on nine dates, ridge and temporal interpolation on
six each, and the calibrated blend on five. Three dates tie. The
largest boosting advantage is 2025-09-08, with RMSE 0.06645 compared
with 0.07484 for the runner-up. Individual scores are in
`rmse_by_date.csv`. The full-chip shortlist is
`boosting_complete_chip_wins.csv`. The broader table
`boosting_wins.csv` also includes wins with partial support.

Run `scripts/run_clear_chip_holdout.py` with the March–October
Landsat caches. Run `scripts/build_acquisition_holdout_qgis.py`
on the output folder to build the QGIS project. The `score_mask.tif`
in each date folder identifies the pixels shared by all methods.

## Recover gaps on the same 66 Landsat holdouts

The [completed QGIS project](../outputs/field_validation/clayton_2005_2026_completed_holdout/completed_holdout.qgz)
uses the same three holdout dates per year and unchanged base-model
predictions wherever they were available. Thirty dates originally
had complete predictions. One of these lacked a complete Landsat
reference, leaving 29 full-chip comparisons.

The original interpolation required a clear Landsat pixel both
before and after the target within 32 days per side. Of 127,602
pixel-dates with incomplete prediction coverage, 68,517 lacked
the earlier bracket, 44,038 lacked the later bracket, 15,040 lacked
both, and seven had two-sided reflectance with invalid NDVI.

Recovery applied the following hierarchy using observations outside
the fixed test set. It first tries NDVI-valid red and NIR on both
sides within 32 days, then within 64 days. Remaining pixels take a
one-sided measurement within 32 or 64 days, followed by the nearest
valid measurement in the same annual cache. The final level covers
1,848 estimates and can use observations up to 224 days away.
The per-date cause, source and age GeoTIFFs show where each step
was needed.

All 66 predictions now cover the full chip. Another 111,431 pixels
can be checked against the original Landsat. Ten dates retain gaps in
their Landsat reference, so their full prediction footprint cannot
be scored. The completed benchmark preserves the original scoring
subset and reports separate RMSE on the newly scoreable pixels.
See `coverage_by_date.csv` and `rmse_by_date.csv`.

Run `scripts/complete_clear_chip_holdout.py` with the original
clear-chip experiment and its matching Landsat cache. Build the
completed QGIS project with `scripts/build_acquisition_holdout_qgis.py`.

## Direct NDVI boosting and evidence for the paper

The existing neighborhood booster learns corrections to red and NIR
reflectance. The new model learns the error in the ridge NDVI
estimate directly. The ridge estimate for each training season is
computed using fits from the other training seasons so the residual
labels reflect out-of-season errors. Both NDVI variants use the same
tree settings and compare the six basic spectral and season features
plus ridge NDVI, with or without the 5 × 5 and 11 × 11 neighborhood
statistics. Forward development acquisitions select each variant's
correction weight. The ablation compares these two tuned variants.

The [historical comparison](../outputs/field_validation/clayton_ndvi_neighborhood_boosting/ndvi_boosting_holdout.qgz)
retains the 66 fixed Clayton acquisitions and exactly the original
matching mask on each 30 m scene. Mean per-date RMSE was 0.08072 for
reflectance boosting and 0.08005 for direct NDVI neighborhood boosting.
The paired change was −0.00067 with a year-block interval of −0.00242
to +0.00114. Direct NDVI boosting had lower RMSE on 28 dates, higher
RMSE on 17 and tied on 21. It had a higher mean RMSE than the NDVI
model without neighborhood features on this cohort, and lower mean
adjacent-pixel gradient RMSE. These measures capture different aspects
of the prediction.

The [later-date check](../outputs/field_validation/clayton_ndvi_boosting_forward_check/rmse_by_date.csv)
fits models on 2005–2020 inputs, selects correction weights using
2021–2023 development acquisitions and scores 11 separate 2024–2026
acquisitions outside the recent Clayton benchmark lists. Both models
may use retained same-year temporal neighbors during reconstruction.
Mean per-date RMSE was 0.07971 for reflectance boosting and 0.07980
for direct NDVI neighborhood boosting. The direct model had lower
RMSE on four dates, higher RMSE on six and tied on one. Direct NDVI
boosting with neighborhoods had lower mean RMSE than its no-context
counterpart on the later-date split. The two comparisons support
continued testing and currently give mixed evidence about an accuracy
advantage.

### Evidence to establish beyond Clayton

1. Freeze the estimator and its correction weights before testing
   geographically separate agricultural sites. Keep whole dates and
   sites together in the split. Use paired per-date RMSE on identical
   observations and uncertainty intervals based on date and site
   blocks. [Roberts et al., structured cross-validation](https://doi.org/10.1111/ecog.02881)
2. Compare the original reflectance booster, the direct NDVI booster,
   a reflectance residual model with the same ridge anchor, and the
   no-neighborhood NDVI variant to isolate the training target,
   anchoring, and neighborhood contributions. Test a new correction
   that uses time to reference and bracket ages as predictors before
   setting its weights on a development block.
3. Evaluate wholly missing acquisitions and replayed clouds with
   known observations inside the hidden footprint. Report NDVI
   RMSE, MAE, spatial gradient error, and coverage by source. For
   claims about the complete daily Landsat–MODIS workflow, include the
   original STAIR-style fusion baseline on the same inputs. [Luo et al., STAIR](https://doi.org/10.1016/j.rse.2018.04.042)

Run `scripts/evaluate_ndvi_boosting.py` followed by
`scripts/check_ndvi_boosting_transfer.py`. The saved calibration
manifests record the training, development, and test dates and weights.
The QGIS builder opens the historical experiment with its matched
comparison layouts and the per-date error-change figure.
