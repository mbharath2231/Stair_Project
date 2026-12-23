# STAIR output downloads

## Manuscript and Clayton viewer December 23

The [manuscript guide](../docs/manuscript/README.md), Word drafts, and editable
workflow figures are available in the checkout. Sign in with the repository
account to open the [December 23 draft release](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-d116841e0234076404e5).
Download `clayton-2025-ndvi-viewer-december-23.zip` and `SHA256SUMS.txt`.
Verify the ZIP against the checksum file and extract it into the repository
root. It creates `outputs/field_validation/clayton_2025_pixel_review/`.
If the December 8 viewer is already there, keep a copy separately before
using the revised folder.

Open `observed.html` for exact observed pixels, `cloud_fills.html` for
single-date fill comparisons, `field_observed.html` for observed field means,
`field_fills.html` for seasonal reconstructed means, and `field_accuracy.html`
for paired errors and complete shared support by field and date. The `values/`
folder contains the corresponding CSVs, including `field_holdout_metrics.csv`.
All five pages work offline after extraction.

The [December 23 study guide](../docs/handoffs/2026-12-23/STAIR_Study_Guide_2026-12-23.docx)
records the results and what to write next. To rebuild the viewer, use the
[December 6 field validation](#clayton-field-validation-december-6) inputs
and the current viewer exporter. The earlier QGIS projects and observation
caches are available through the releases below.

## Clayton Landsat coverage and NDVI boosting December 11

Sign in with the repository account and open the
[December 11 draft release](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-b681daff4f7a8cc71e72).
Verify the four ZIPs against `SHA256SUMS.txt` and extract them into the
repository root. The QGIS projects use paths relative to their result
folders. Keep them with the extracted GeoTIFFs and field boundaries.

| ZIP | Contents and extraction paths |
| --- | --- |
| `clayton-cloud-replay-modis.zip` | Original cloud footprints, per-date and per-footprint scores, model fits, and `cloud_replay_modis.qgz` under `outputs/field_validation/clayton_cloud_replay_modis/` |
| `clayton-clear-chip-holdouts.zip` | All 66 original holdouts, per-date and per-field scores, `clear_chip_holdout.qgz`, and the offline `visual_review/clayton-clear-boosting-wins.html` under `outputs/field_validation/clayton_2005_2026_clear_chip_holdout/` |
| `clayton-completed-landsat-holdouts.zip` | Gap-recovered maps, source and age rasters, coverage and RMSE tables, and `completed_holdout.qgz` under `outputs/field_validation/clayton_2005_2026_completed_holdout/` |
| `clayton-ndvi-boosting-validation.zip` | Historical and later-date comparisons, model fits, calibration manifests, and figures under `outputs/field_validation/clayton_ndvi_neighborhood_boosting/` and `outputs/field_validation/clayton_ndvi_boosting_forward_check/`. Open `ndvi_boosting_holdout.qgz` in the historical folder. |

Start with `completed_holdout.qgz` to inspect coverage on all 66 dates
and the recovery source for each pixel. Open the offline viewer for the
nine original full-chip dates where boosting had the lowest RMSE.
The history and later-date CSVs give the paired individual scores for
the new NDVI model.

The [December 11 study guide](../docs/handoffs/2026-12-11/STAIR_Study_Guide_2026-12-11.docx)
explains the findings, their limits, and how to resume. For refits,
extract the observation caches described under the
[December 9 handoff](#clayton-three-date-landsat-holdouts-december-9).
Replaying cloud footprints also requires the December 9 holdout, tuning,
and blend outputs. The
[field validation notes](../docs/FIELD_COMPARISON.md#replay-measured-cloud-footprints-on-clear-landsat)
give the entry points for each experiment.

## Clayton three-date Landsat holdouts December 9

Sign in with the repository account and open the
[December 9 draft release](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-b2852f4bf159b4e556c2).
Verify the ZIPs against `SHA256SUMS.txt` and extract each ZIP into the
repository root. Keep the GeoTIFFs and QGIS project folders together.

| ZIP | Contents and extraction paths |
| --- | --- |
| `clayton-clear-holdouts-and-boosting-tuning.zip` | Three-date 2024 pilot, the original 66-date test, and its boosting tuning run under `outputs/field_validation/clayton_2024_acquisition_holdout/`, `clayton_2005_2026_three_dates_per_year/`, and `clayton_blank_boosting_tuning/` |
| `clayton-moderate-cloud-holdouts.zip` | Original 66 cloudy acquisitions, withheld red and NIR observations, reconstructed GeoTIFFs, QA and scoring masks, model fits, density curves and QGIS projects in `outputs/field_validation/clayton_2005_2026_moderate_cloud_holdout/` and `clayton_2005_2026_moderate_cloud_holdout_tuned/` |
| `clayton-original-cloud-mask-and-hybrid-qgis.zip` | Same-footprint NDVI maps, per-date and per-field RMSE, the base and hybrid QGIS projects, and two browser viewers in `outputs/field_validation/clayton_2005_2026_original_cloud_mask/` and `clayton_2005_2026_cloud_mask_hybrid/` |
| `clayton-holdout-inputs-december-9.zip` | The 2025 and 2026 red and NIR caches under `data/ndvi_inputs/march_october/`, original and supplemental cloud QA, field boundaries and the training provenance manifest under `data/ndvi_inputs/` |

Start with `original_cloud_mask.qgz` in the hybrid folder. Its 66
date layouts preserve the original cloud footprint and compare
temporal, ridge, boosting and the blend. The `rmse_by_date.csv`
gives all individual scores. In the original-cloud-mask folder,
`visual_review/landsat-rmse-by-date.html` shows per-date and
per-field RMSE, and `visual_review/landsat-boosting-wins.html` shows
the 30 dates where boosting had the lowest RMSE. The RMSE chart uses
the hosted chart runtime.

For offline model refits, also extract the 2005–2024 cache files
from `clayton-reflectance-input-cache-2005-2025.zip` in the
[historical handoff](#clayton-historical-imagery-and-validation).
Extract the December 9 inputs last to use the archived 2025 and 2026
files for this split. The
[December 9 study guide](../docs/handoffs/2026-12-09/STAIR_Study_Guide_2026-12-09.docx)
summarizes the experiments, shared scoring masks, and reproduction steps.

## STAIR workflow and boosting evidence December 8

These figures, the editable Draw.io diagrams, and the exact evaluation
data are available in the checkout.

| Deliverable | Location |
| --- | --- |
| Manuscript workflow in Mermaid | [Editable source and caption](project_workflow/STAIR_workflow_mermaid.md), [SVG](project_workflow/STAIR_workflow_mermaid.svg) |
| Unified Landsat–MODIS workflow | [PDF](project_workflow/STAIR_project_workflow.pdf), [Draw.io](project_workflow/STAIR_project_workflow.drawio), [PNG](project_workflow/STAIR_project_workflow.png), [Editable PNG](project_workflow/STAIR_project_workflow.drawio.png) |
| Mathematical workflow | [PDF](project_workflow/STAIR_mathematical_workflow.pdf), [Draw.io](project_workflow/STAIR_mathematical_workflow.drawio), [PNG](project_workflow/STAIR_mathematical_workflow.png) |
| Neighborhood boosting evaluation | [Four-figure report](boosting_evidence/STAIR_boosting_evidence.pdf), [paired data](boosting_evidence/paired_evidence.json), [individual figures](boosting_evidence/) |

To rebuild the evaluation, first extract `clayton-cnn-spatial.zip` and
`clayton-recurrent-spatial.zip` from the
[November 25 draft release](#clayton-deep-learning-spatial-validation-november-25)
into the repository root. Using the project Python, run
`python scripts/build_boosting_evidence.py`. The regenerated figures and
JSON go to `outputs/spatial_validation/clayton_boosting_evidence/`.
The [December 8 supplement](../docs/handoffs/2026-12-08/STAIR_Fusion_and_Boosting_Supplement_2026-12-08.docx)
explains the paired comparisons, the scope of the River Raisin pilot,
and the input needed to run native-grid MODIS restoration for Clayton.

## Clayton NDVI viewer December 8

Sign in to GitHub and download
`clayton-2025-ndvi-pixel-and-field-viewer.zip` and `SHA256SUMS.txt` from
the [December 8 draft release](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-31ac8f6411907f7a1ca3).
Verify the ZIP's SHA-256 hash and extract it into the repository root.
The folder is `outputs/field_validation/clayton_2025_pixel_review/`.
Keep the HTML, JavaScript, CSS and `values/` together. The viewer runs
offline after extraction.

| Open | Contents |
| --- | --- |
| `field_observed.html` | Full-field original Landsat means and dates with incomplete coverage |
| `field_fills.html` | Adaptive, ridge and boosting field means on gap dates |
| `observed.html` | Original NDVI by acquisition for a selected 30 m field pixel |
| `cloud_fills.html` | Date maps, gap-only curves and exact pixel estimates with their sources |
| `values/` | Per-field observed and filled pixel records and all 165 field-date summaries |

To regenerate the viewer, first extract
`clayton-2025-field-timeseries-qgis.zip` from the
[December 6 field validation release](#clayton-field-validation-december-6).
Its larger-field run contains the existing NDVI and origin GeoTIFF stacks.
Run the [viewer exporter](../scripts/export_field_pixel_review.py) with
a new `--output` directory. Open `observed.html` for the exact-pixel time
series or `field_observed.html` for fixed-footprint field means. The pixel
view links to the separate single-date map comparison in `cloud_fills.html`.
The field view links to the full reconstructed season in `field_fills.html`.
Missing observations and unresolved fills have blank NDVI values.

When the larger-field run includes `controlled_holdout_metrics.csv`, the
exporter adds the paired scores in `field_accuracy.html` and
`values/field_holdout_metrics.csv`. The summary averages the per-date
pixel scores using dates with complete shared support. The acquisition
table also shows scores from dates with partial matched coverage.
Field-mean RMSE uses the error in the complete field mean on those same
full-support dates. See the
[December 8 study guide](../docs/handoffs/2026-12-08/STAIR_Study_Guide_2026-12-08.docx)
for the original viewer and the archived definitions.

## Clayton field validation December 6

Sign in to GitHub and open the [December 6 draft release](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-601fd827dd2389a42063).
Download the ZIPs you need and `SHA256SUMS.txt`. Verify each download
against its listed SHA-256 hash and extract the archives into the repository
root. The QGIS projects use relative paths.

| ZIP | Extracted results |
| --- | --- |
| `clayton-2026-cloud-and-modis-qgis.zip` | Latest six-date validation, QGIS project, GeoTIFFs, density plots, CSVs, and blank-scene checkpoints in `outputs/field_validation/clayton_2026_cloud_and_modis/` |
| `clayton-2025-field-timeseries-qgis.zip` | Seasonal NDVI curves, original/restored maps, models' pixel origins, and QGIS projects in `outputs/field_validation/clayton_2025_large_fields/` and `outputs/field_validation/clayton_2025_fields/` |
| `clayton-2005-2026-annual-holdouts-qgis.zip` | Original, ridge, and boosting comparisons, QA-matched densities, and model/split audits in `outputs/field_validation/clayton_2024_acquisition_holdout/`, `clayton_2005_2026_acquisition_holdout/`, `clayton_2005_2026_matched_comparison/`, and `clayton_2005_2026_cloudy_density/` under the same parent |
| `clayton-boosting-and-blank-scene-diagnostics.zip` | Full date results, illustrative density plots, and blank-scene training comparison in `outputs/field_validation/clayton_cloudy_boosting_benchmark/` and `outputs/field_validation/clayton_blank_scene_training_check/` |
| `clayton-field-validation-inputs.zip` | 2025–2026 reflectance caches, 2005–2026 QA cloud/shadow masks, field contexts, model checkpoints, and model provenance in `data/ndvi_inputs/` |

Start with `outputs/field_validation/clayton_2026_cloud_and_modis/clayton_2026_validation.qgz`.
For the per-year comparison, open `matched_annual_comparison.qgz` in the
matched comparison folder. For the farm-field seasonal curves, open
`field_comparison.qgz` in the larger-fields folder. Get the separate
[historical reflectance input cache](#clayton-historical-imagery-and-validation)
for offline refits on 2005–2024. The [December 6 Word guide](../docs/handoffs/2026-12-06/STAIR_Study_Guide_2026-12-06.docx)
contains the professor briefing, verified results and the next validation.

## Larger Clayton fields November 30

The latest local QGIS project is
`outputs/field_validation/clayton_2025_large_fields/field_comparison.qgz`.
The portable archive is
`outputs/field_validation/clayton-2025-large-fields-qgis.zip`.
This revision follows approximate cultivated boundaries for three larger
fields of 48.195, 40.91025 and 13.93 ha. It includes all 55 March–October
2025 Landsat acquisitions, original and restored NDVI, seasonal curves,
natural cloud examples, and paired linear/nonlinear holdout metrics.
The editable boundaries await user review. A dated 2022 aerial background
supports boundary review only; the analysis uses 2025 Landsat.

Start with the candidate review layout, then each field's seasonal curve,
natural cloud maps and controlled errors. The 2025 Sentinel-2 context and
2022 NAIP context have separate dated layer names. The source definition
and reproduction steps are in [the field workflow](../docs/FIELD_COMPARISON.md).
This output is included in the [December 6 field validation release](#clayton-field-validation-december-6).

## Clayton field-level comparison November 30

The current local package is
`outputs/field_validation/clayton_2025_fields/field_comparison.qgz`.
`outputs/field_validation/clayton-2025-fields-qgis.zip` contains the same
portable package with repository-relative extraction paths. It has
three editable candidate field interiors, all 55 March–October 2025
Landsat acquisition dates, original/restored NDVI TIFFs and temporal
stacks, linear/nonlinear comparisons, controlled mask tests and
per-field seasonal curves. The polygons await review and are not
verified full field boundaries.

See [the field workflow](../docs/FIELD_COMPARISON.md) for review steps,
model installation and reproduction. `README.txt`, `FINDINGS.txt` and
the CSVs inside the package describe results and limitations. The
QGIS and raster verification JSON files record the export checks.
The [December 6 field validation release](#clayton-field-validation-december-6) includes this earlier comparison.

## Clayton deep learning spatial validation November 25

Sign in to GitHub with the repository account and open the
[November 25 spatial validation draft release](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-09b011ce34b8e5743536).
Download the ZIPs and `SHA256SUMS.txt`, verify the checksums, and extract
each ZIP into the repository root.

| ZIP | Contents and destination |
| --- | --- |
| `clayton-cnn-spatial.zip` | Original CNN benchmark, two checkpoints, 1,216 GeoTIFFs, cloud and stripe density curves, two QGIS projects, and scores in `outputs/spatial_validation/clayton_cnn_2005_2025/` |
| `clayton-cnn-tuning.zip` | Forward cross-validation, tuned checkpoint, and paired 2025 test results in `outputs/spatial_validation/clayton_cnn_rolling_2005_2025/` |
| `clayton-recurrent-spatial.zip` | Pixel LSTM and ConvLSTM checkpoints, 640 GeoTIFFs, two QGIS projects, and cross-validation, consecutive-gap, tile-change, structure, and pooled metrics in `outputs/spatial_validation/clayton_recurrent_2005_2025/` |

Open `spatial_history_cloud.qgz` or `spatial_history_stripes.qgz` inside
either mapped benchmark folder. In **Project → Layouts → NDVI | Selected
date comparisons**, compare the estimates and withheld Landsat on the
same NDVI scale. Keep each project beside its `rasters/` directory.
The [November 25 study guide](../docs/handoffs/2026-11-25/STAIR_Study_Guide_2026-11-25.docx)
has the full table of 20 methods and a reproduction checklist. For offline
training, also extract the [historical input cache](#clayton-historical-imagery-and-validation)
and [November 23 nonlinear baseline](#clayton-spatial-correction-and-nonlinear-models-november-23).

## Clayton 2024 time series and map sheets November 24

Sign in to GitHub with the repository account and open the
[November 24 time-series handoff](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-d2225b9b4dddddd99a2c).
Download the archives you need and `SHA256SUMS.txt`. Verify each ZIP's
checksum and extract it into the repository root. Every release ZIP
contains repository-relative paths.

| ZIP | Contents and destination |
| --- | --- |
| `clayton-2024-acquisition-restoration-qgis.zip` | Latest original/restored comparison for all 55 Landsat acquisition dates, 555 GeoTIFFs, both seasonal curves, 12 map-sheet PNGs and a 16-layout QGIS project in `outputs/daily_ndvi/clayton_2024_acquisition_restoration/` |
| `clayton-2024-observed-landsat-qgis.zip` | Actual QA-screened Landsat observations, observed-only monthly maps, fixed-footprint seasonal curve and QGIS project in `outputs/daily_ndvi/clayton_2024_landsat_observed_march_october/` |
| `clayton-2024-daily-ndvi-qgis.zip` | Initial full-calendar daily Landsat–MODIS NDVI run, source flags, monthly and seasonal review and QGIS project in `outputs/daily_ndvi/clayton_2024_timeseries/` |
| `clayton-2024-input-cache.zip` | QA-screened Landsat and MODIS NIR/red arrays with boundary padding and scene provenance in `data/ndvi_inputs/clayton_2024.npz` |

Start with `landsat_restoration_time_series.qgz` in the latest comparison
folder. Open **Project → Layouts → Original NDVI | All 55 dates** and
**Restored NDVI | All 55 dates** for the seasonal map overviews. Each series
also has five numbered sheets, with up to 12 acquisition maps per sheet.
The source GeoTIFFs, CSV and curves travel with the project. Keep the
extracted directory structure together.

The observed-only project is `landsat_observed_time_series.qgz`. The initial
daily review project is `review/clayton_ndvi_time_series.qgz` inside its
run folder. The [November 24 study guide](../docs/handoffs/2026-11-24/STAIR_Study_Guide_2026-11-24.docx)
explains their different sampling and the next analysis steps. See the
[continuation guide](../docs/CONTINUATION.md) for reproduction commands.

## Clayton spatial correction and nonlinear models November 23

Sign in with the GitHub account used for this repository and open the
[November 23 spatial handoff](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-9230addca07727320612).
Verify each downloaded ZIP against `SHA256SUMS.txt` and extract it into
the repository root. Keep each QGIS project beside its `rasters/` folder.

| ZIP | Contents and destination |
| --- | --- |
| `clayton-nonlinear-spatial.zip` | Latest benchmark, fitted models, 1,088 GeoTIFFs, QGIS projects, density curves, and scores in `outputs/spatial_validation/clayton_nonlinear_2005_2025/` |
| `clayton-matched-season-spatial.zip` | March–October ridge comparison and additional spatial and temporal metrics in `outputs/spatial_validation/clayton_full_season_history_2005_2025/` |
| `clayton-harmonized-spatial.zip` | Matched Landsat harmonization run in `outputs/spatial_validation/clayton_harmonization_2005_2025/`, plus `data/ndvi_inputs/march_october/landsat_mixed_provenance.npz` for offline reproduction |
| `clayton-six-month-spatial.zip` | Earlier March–August comparison and full-season scores in `outputs/spatial_validation/clayton_history_2005_2025/` |

Start with `spatial_history_cloud.qgz` or `spatial_history_stripes.qgz`
in the latest benchmark directory. In QGIS, open **Project → Layouts →
NDVI | Selected date comparisons**. Get the separate historical input
cache below if you need to rerun training. Read the
[November 23 study guide](../docs/handoffs/2026-11-23/STAIR_Clayton_Study_Guide_2026-11-23.docx)
for the results and the next experiment.

## Clayton Landsat and MODIS comparison

Sign in to GitHub with the account used for this repository and download
`clayton-sensor-comparison.zip` from the draft release. It contains the six
linear fits, 352 GeoTIFFs, QGIS layouts, and evaluation results. Verify
the archive against `SHA256SUMS.txt` and extract it into the repository
root. [Sensor comparison handoff](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-9ec4a8fa9ad617609df6)

Open
`outputs/fusion_validation/sensor_comparison_2005_2025/training_history_comparison.qgz`
and keep its `rasters/` folder beside it. To rerun training, use the
historical input cache listed below and the
[sensor comparison instructions](../docs/TRAINING_HISTORY_COMPARISON.md#separate-landsat-and-modis-inputs).

## Clayton training comparison and cloud validation, November 18

The [training and cloud validation handoff](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-b2806ae9169ed4d2b92d)
contains the trained models and the QGIS reviews from this checkpoint.
Sign in with the GitHub account used for this repository to access the
draft release. Extract both ZIPs into the repository root and verify
their SHA-256 checksums using the release's `SHA256SUMS.txt`.

| ZIP | Contents |
| --- | --- |
| `clayton-training-history-qgis-and-models.zip` | Both fitted ridge corrections, 224 GeoTIFFs for withheld 2025 acquisitions, metrics, plots and the fixed-scale NIR/red/NDVI QGIS project |
| `clayton-cloud-fill-validation.zip` | Five-stage reflectance and NDVI QGIS projects, their TIFFs, and cloud holdout density reports |

Open
`outputs/fusion_validation/history_comparison_2005_2025/training_history_comparison.qgz`
for the training comparison. Its `rasters/` folder must remain beside
the project. The training periods are March–October 2005–2024 and
March–August 2024, with 2025 reserved for evaluation.
The [comparison guide](../docs/TRAINING_HISTORY_COMPARISON.md) records the
model choice, results, limitations and exact reproduction commands.

To rerun training, also download
`clayton-reflectance-input-cache-2005-2025.zip` from the historical
handoff below and extract it into the repository root. The cached
experiment runs offline. Source code and setup instructions are on
branch `codex/stair-fcc-handoff`.

## Clayton historical imagery and validation

Sign in with a GitHub account that can push to this repository and open the
[Clayton historical handoff](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-d2de7b254ab20b9d8f7c)
draft release. Extract the ZIPs you want into the repository root. Each
archive contains its repository-relative paths. Use the release's
`SHA256SUMS.txt` to verify the downloads.

| ZIP | Contents |
| --- | --- |
| `clayton-fcc-2005-2025.zip` | March–October Landsat and MODIS false-color TIFFs and the shared QGIS style |
| `clayton-reflectance-input-cache-2005-2025.zip` | Historical Red and NIR inputs for model reruns |
| `clayton-reflectance-geotiffs-2005-2025.zip` | Landsat and MODIS annual Red and NIR TIFFs |
| `clayton-ndvi-2005-2025.zip` | Historical NDVI outputs, source layers, and reports |
| `clayton-ndvi-2016-2025-full-year.zip` | Earlier full-year NDVI inputs and outputs |
| `clayton-pilot-qgis-and-validation.zip` | Weekly fusion, temporal, and spatial validation outputs |

For the false-color images, open TIFFs in
`data/clayton_fcc_march_october/<year>/Landsat/` or `<year>/MODIS/`.
The 2005 historical review project uses both the historical NDVI and
reflectance GeoTIFF ZIPs. See the [work checkpoint](../docs/WORK_STATE.md)
for dataset details and reproduction commands.

## Clayton Township March and April fusion

| Week | QGIS archive |
| --- | --- |
| March 13–19, 2024 | [March fusion ZIP](STAIR_Clayton_March_2024_QGIS.zip) |
| April 14–20, 2024 | [April fusion ZIP](STAIR_Clayton_April_2024_QGIS.zip) |

Each ZIP contains seven 30 m fused reflectance GeoTIFFs, seven MODIS GeoTIFFs
aligned to the same grid, one withheld Landsat benchmark GeoTIFF, and the
validation report. Extract the ZIP and open `fusion_week.qgz` beside its
GeoTIFFs. In QGIS, choose **Project → Layouts → FCC week comparison**.

The [weekly fusion runner](../scripts/run_fusion_week.py) generates the
rasters. The [QGIS builder](../scripts/build_fusion_qgis.py) creates the
project. See the [spring run commands](../docs/WORK_STATE.md#spring-2024-qgis-examples).

## River Raisin watershed handoff

The November 16 handoff includes both River Raisin watershed runs, the
Clayton spring validation, and the cached Landsat inputs. Sign in with a
GitHub account that can push to this repository, then open the
[River Raisin watershed handoff](https://github.com/mbharath2231/Stair_Project/releases/tag/untagged-75d14956f6d77391eb32)
draft release and download the ZIPs you need.

| ZIP | Contents |
| --- | --- |
| `raisin-watershed-modis-fill.zip` | Revised five-day run with expanded MODIS restoration and QGIS gap diagnostics |
| `raisin-watershed-original.zip` | Original five-day watershed run and QGIS gap review |
| `clayton-spring-validation.zip` | March and April fusion outputs and the spring NDVI project |
| `raisin-landsat-cache.zip` | Cached Landsat inputs for rerunning the watershed workflow |

Extract the ZIPs directly into `outputs/fusion_validation/`. Each archive
contains its run or cache folder. For the latest run, open
`outputs/fusion_validation/raisin_2022-07-22_modis_fill/raisin_fusion_gap_review.qgz`
in QGIS. Keep the GeoTIFFs alongside the project in their extracted folders.
The draft release also includes `SHA256SUMS.txt` for archive verification.

The extracted files under `outputs/fusion_validation/` are ignored by Git.
See the
[device handoff guide](../docs/CONTINUATION.md) and
[watershed pilot results](../docs/WATERSHED_PILOT.md).
