#!/usr/bin/env python3
"""Visualize paired evidence for neighborhood boosting from the archived Clayton holdouts."""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_spatial_history import read_ndvi
from stair.validation import make_holdout

SPATIAL = ROOT / "outputs/spatial_validation"
BOOST = "twenty_full_spatial_boosting"
ADAPTIVE = "adaptive"
RIDGE = "twenty_full"
BASELINES = (ADAPTIVE, RIDGE)
METHODS = (ADAPTIVE, RIDGE, BOOST)
NAMES = {ADAPTIVE: "Adaptive STAIR", RIDGE: "Long-history ridge", BOOST: "Neighborhood boosting"}
PATTERNS = {"cloud": "Cloud-shaped gaps", "stripes": "Stripe gaps"}
STRATA = ("Below 0.25", "0.25 to <0.65", "0.65 or above")
DARK = "#142A38"
MUTED = "#45606F"
GRID = "#DCE6EB"
TEAL = "#146D80"
ORANGE = "#A44F27"
BLUE = "#2166A0"
RUST = "#AD4E36"
COLORS = {ADAPTIVE: TEAL, RIDGE: ORANGE, BOOST: "#24634B"}
REPEATS = 5000
SEED = 20261118


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def band_scores(truth, estimate):
    error = estimate - truth
    abs_error = np.abs(error)
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(abs_error)),
        "p90_absolute_error": float(np.quantile(abs_error, .90)),
        "large_error_rate": float(np.mean(abs_error > .10)),
        "bias": float(np.mean(error)),
    }


def pct_gain(baseline, boosting):
    return 100 * (1 - np.asarray(boosting) / np.asarray(baseline))


def collect(pattern, report, archive, run, cnn):
    width, height = report["grid"]["dimensions"]
    gap = make_holdout((height, width), pattern)
    archived = archive["patterns"][pattern]["dates"]
    rows, samples, examples = [], [], {}
    for current, prior in zip(report["patterns"][pattern]["dates"], archived, strict=True):
        day = current["date"]
        if (day, current["reference"]) != (prior["date"], prior["reference"]):
            raise ValueError(f"Date or reference mismatch in {pattern} on {day}")
        stacks = [
            {name: directory / path for name, path in record["rasters"].items() if name != "masked"}
            for directory, record in ((cnn, prior), (run, current))
        ]
        arrays = {name: read_ndvi(stacks[1][name], report["grid"]) for name in ("truth", *METHODS)}
        eligible = gap & np.isfinite(arrays["truth"])
        common = eligible.copy()
        for stack in stacks:
            for name, path in stack.items():
                if name != "truth":
                    common &= np.isfinite(read_ndvi(path, report["grid"]))
        actual = current["scores"]["NDVI"]
        if int(common.sum()) != actual["common_pixels"] or int(eligible.sum()) != actual["eligible_pixels"]:
            raise ValueError(f"Scoring footprint differs in {pattern} on {day}")
        if not common.any():
            continue
        values = {name: image[common].astype(np.float64) for name, image in arrays.items()}
        scores = {name: band_scores(values["truth"], values[name]) for name in METHODS}
        for name in METHODS:
            for metric in ("mae", "rmse"):
                np.testing.assert_allclose(scores[name][metric], actual["methods"][name][metric],
                                           rtol=0, atol=3e-8, err_msg=f"{pattern} {day} {name}")
        rows.append({"date": day, "common": int(common.sum()), "eligible": int(eligible.sum()), "scores": scores})
        samples.append(values)
        if pattern == "cloud":
            examples[day] = (arrays, common, gap)
    values = {name: np.concatenate([sample[name] for sample in samples]) for name in ("truth", *METHODS)}
    counts = sum(row["common"] for row in rows)
    pooled = {name: band_scores(values["truth"], values[name]) for name in METHODS}
    expected = report["patterns"][pattern]["march_october"]["summary"]["NDVI"]
    for name in METHODS:
        assert counts == expected[name]["pixels"]
        for metric in ("mae", "rmse"):
            np.testing.assert_allclose(pooled[name][metric], expected[name][metric], rtol=0, atol=3e-8)
    return rows, pooled, values, examples


def paired_intervals(rows, pooled):
    intervals = {name: {} for name in BASELINES}
    months = sorted({r["date"][:7] for r in rows})
    block_counts = np.array([sum(r["common"] for r in rows if r["date"].startswith(month))
                             for month in months])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(months), size=(REPEATS, len(months)))
    counts = block_counts[draws].sum(axis=1)
    for metric, power in (("rmse", 2), ("mae", 1)):
        errors = {}
        for name in METHODS:
            block = np.array([sum(row["scores"][name][metric] ** power * row["common"]
                                  for row in rows if row["date"].startswith(month)) for month in months])
            errors[name] = (block[draws].sum(axis=1) / counts) ** (1 / power)
        for comparator in BASELINES:
            gains = pct_gain(errors[comparator], errors[BOOST])
            diff = errors[comparator] - errors[BOOST]
            intervals[comparator][metric] = {
                "reduction_percent": float(pct_gain(pooled[comparator][metric], pooled[BOOST][metric])),
                "reduction_percent_95_interval": np.quantile(gains, [.025, .975]).tolist(),
                "baseline_minus_boost_95_interval": np.quantile(diff, [.025, .975]).tolist(),
            }
    return intervals


def greenness_scores(values):
    truth = values["truth"]
    split = (truth < .25, (truth >= .25) & (truth < .65), truth >= .65)
    return {
        label: {"pixels": int(group.sum()),
                "rmse": {name: band_scores(truth[group], values[name][group])["rmse"] for name in METHODS}}
        for label, group in zip(STRATA, split, strict=True)
    }


def build_data(report, archive, run, cnn):
    results, cases = {}, {}
    for pattern in PATTERNS:
        rows, pooled, values, examples = collect(pattern, report, archive, run, cnn)
        primary = report["patterns"][pattern]["march_october"]
        intervals = paired_intervals(rows, pooled)
        for base in BASELINES:
            published = primary["month_block_bootstrap"]["NDVI"]["comparisons"].get(f"{BOOST}_minus_{base}")
            if published:
                np.testing.assert_allclose(intervals[base]["rmse"]["baseline_minus_boost_95_interval"],
                                           -np.array(published["percentile_95_interval"][::-1]), rtol=0, atol=3e-8)
        results[pattern] = {
            "dates": rows, "score_support": sum(r["common"] for r in rows), "pooled": pooled,
            "month_blocks": len({r["date"][:7] for r in rows}),
            "paired_month_block_bootstrap": intervals, "greenness": greenness_scores(values),
            "rmse_date_wins": {
                comparator: sum(r["scores"][BOOST]["rmse"] < r["scores"][comparator]["rmse"] for r in rows)
                for comparator in BASELINES
            },
        }
        cases.update(examples)
    return results, cases


def figure(title, subtitle, size=(13, 7.2)):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(.055, .943, title, fontsize=22, fontweight="bold", color=DARK, va="top")
    fig.text(.055, .883, subtitle, fontsize=11, color=MUTED, va="top")
    return fig


def footer(fig, message):
    fig.text(.055, .027, message, fontsize=9, color=MUTED, va="bottom", linespacing=1.45)


def clean_axis(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=10, colors=MUTED)
    ax.set_axisbelow(True)


def plot_intervals(results):
    fig = figure("Neighborhood boosting reduces pooled NDVI error",
                 "Clayton 2025 Landsat holdouts  |  Same reference pixels for all methods  |  32 acquisition dates per mask")
    columns = fig.add_gridspec(1, 2, left=.215, right=.947, top=.767, bottom=.244, wspace=.42)
    ordered = [(pattern, comparator) for pattern in PATTERNS for comparator in BASELINES]
    row_labels = [f"{PATTERNS[pattern]}\nvs {NAMES[comparator]}" for pattern, comparator in ordered]
    limits = [results[pattern]["paired_month_block_bootstrap"][comparator][metric]["reduction_percent_95_interval"]
              for pattern, comparator in ordered for metric in ("mae", "rmse")]
    left = min(0, min(low for low, _ in limits)) - .7
    right = max(0, max(high for _, high in limits)) + 1.9
    for col, metric in enumerate(("mae", "rmse")):
        ax = fig.add_subplot(columns[0, col])
        clean_axis(ax)
        ax.set_title(metric.upper() + " reduction", loc="left", pad=18, fontsize=15, fontweight="bold", color=DARK)
        ax.axvline(0, color=MUTED, ls=(0, (4, 3)), lw=1.2)
        ax.set_xlim(left, right)
        ax.set_ylim(3.6, -.75)
        ax.grid(axis="x", color=GRID, linewidth=.8)
        ax.set_yticks(range(len(ordered)), row_labels if col == 0 else [])
        if col:
            ax.set_yticks([])
        ax.set_xlabel("Relative reduction in error (%)", color=MUTED, fontsize=11, labelpad=10)
        for row, (pattern, comparator) in enumerate(ordered):
            result = results[pattern]
            estimate = result["paired_month_block_bootstrap"][comparator][metric]
            point = estimate["reduction_percent"]
            low, high = estimate["reduction_percent_95_interval"]
            ax.errorbar(point, row, xerr=[[point - low], [high - point]], fmt="o",
                        color=COLORS[comparator], capsize=4, lw=2, ms=7)
            start = result["pooled"][comparator][metric]
            end = result["pooled"][BOOST][metric]
            ax.text(high + .17, row, f"{point:+.1f}%", va="center", fontsize=10, color=DARK, weight="bold")
            ax.text(point, row + .29, f"{start:.5f} → {end:.5f}", ha="center",
                    va="center", fontsize=9, color=MUTED)
    n_cloud, n_stripes = (results[pattern]["score_support"] for pattern in PATTERNS)
    footer(fig, "Dots show the pooled reduction. Bars show paired 95% percentile intervals from 5,000 resamples of eight calendar-month blocks.\n"
                f"Positive values favor boosting. Shared scoring data include {n_cloud:,} cloud and {n_stripes:,} stripe pixel-dates.")
    return fig


def plot_dates_and_greenness(results):
    fig = figure("Gains vary by acquisition and vegetation level",
                 "Clayton 2025  |  Positive changes favor neighborhood boosting  |  RMSE uses the same valid pixels on each date",
                 size=(13, 8.4))
    gs = fig.add_gridspec(2, 2, left=.092, right=.953, top=.762, bottom=.133, wspace=.33, hspace=.46,
                          width_ratios=[1.55, 1])
    for row, (pattern, title) in enumerate(PATTERNS.items()):
        data = results[pattern]
        dates = [date.fromisoformat(record["date"]) for record in data["dates"]]
        ax = fig.add_subplot(gs[row, 0])
        clean_axis(ax)
        ax.set_title(f"{title} by date", loc="left", pad=11, fontsize=14, weight="bold", color=DARK)
        ax.axhline(0, color=MUTED, ls=(0, (4, 3)), lw=1.1)
        ax.yaxis.grid(color=GRID)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_xlim(date(2025, 3, 7), date(2025, 11, 1))
        ax.set_ylim(-.015, .022)
        ax.set_ylabel("Baseline RMSE − boost RMSE", fontsize=9, color=MUTED, labelpad=8)
        for comparator, marker in zip(BASELINES, ("o", "D"), strict=True):
            scores = data["dates"]
            diff = [entry["scores"][comparator]["rmse"] - entry["scores"][BOOST]["rmse"]
                    for entry in scores]
            ax.scatter(dates, diff, s=25, marker=marker, color=COLORS[comparator],
                       alpha=.88, edgecolor="white", linewidth=.4)
        wins = data["rmse_date_wins"]
        ax.text(.017, .96, f"Wins   {wins[ADAPTIVE]}/{len(dates)} vs adaptive     {wins[RIDGE]}/{len(dates)} vs ridge",
                transform=ax.transAxes, va="top", fontsize=9.3, color=DARK)
        grouped = fig.add_subplot(gs[row, 1])
        clean_axis(grouped)
        grouped.set_title(f"{title} by observed NDVI", loc="left", pad=11, fontsize=14, weight="bold", color=DARK)
        grouped.axvline(0, color=MUTED, ls=(0, (4, 3)), lw=1.1)
        grouped.xaxis.grid(color=GRID)
        grouped.set_xlim(-12, 10)
        grouped.set_ylim(2.63, -.64)
        grouped.set_yticks(range(3), [f"{name}\n{data['greenness'][name]['pixels']:,} pixels × dates"
                                      for name in STRATA])
        grouped.tick_params(axis="y", labelsize=8.5)
        grouped.set_xlabel("RMSE reduction (%)", color=MUTED, fontsize=10)
        for index, comparator in enumerate(BASELINES):
            for y, group in enumerate(data["greenness"].values()):
                values = group["rmse"]
                gain = pct_gain(values[comparator], values[BOOST])
                grouped.barh(y + (index - .5) * .28, gain, height=.25, color=COLORS[comparator])
    handles = [Line2D([0], [0], marker=marker, linestyle="none", color=COLORS[baseline],
                      label=f"vs {NAMES[baseline]}", markersize=7)
               for baseline, marker in zip(BASELINES, ("o", "D"), strict=True)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.055, .849),
               frameon=False, ncol=2, fontsize=10, labelcolor=DARK, handletextpad=.3)
    footer(fig, "Each point is an acquisition. NDVI groups use the withheld Landsat value for retrospective diagnosis.\n"
                "Group bars are descriptive estimates. Low and high NDVI groups can differ in location and number of observations.")
    return fig


def plot_maps(results, cases):
    rows = [row for row in results["cloud"]["dates"] if row["common"] / row["eligible"] >= .90]
    if len(rows) < 2:
        raise ValueError("At least two well-supported cloud examples are required.")

    def gain(row):
        return row["scores"][ADAPTIVE]["rmse"] - row["scores"][BOOST]["rmse"]

    selected = [max(rows, key=gain), min(rows, key=gain)]
    fig = figure("Where boosting improves or worsens reconstruction",
                 "Cloud holdouts  |  Largest and smallest gains versus adaptive STAIR among dates with ≥90% shared support",
                 size=(13, 8.8))
    gs = fig.add_gridspec(2, 4, left=.14, right=.957, top=.80, bottom=.157, hspace=.17, wspace=.07)
    difference_cmap = LinearSegmentedColormap.from_list("paired_gain", [RUST, "#F7F8F6", BLUE])
    for row_index, record in enumerate(selected):
        day = record["date"]
        images, common, gap = cases[day]
        gain_grid = np.abs(images[ADAPTIVE] - images["truth"]) - np.abs(images[BOOST] - images["truth"])
        baseline = record["scores"][ADAPTIVE]["rmse"]
        boosted = record["scores"][BOOST]["rmse"]
        axes = [fig.add_subplot(gs[row_index, col]) for col in range(4)]
        for col, ax in enumerate(axes):
            ax.set_axis_off()
            if col != 3:
                label = ("Withheld Landsat", "Adaptive STAIR", "Neighborhood boosting")[col]
                image = images[("truth", ADAPTIVE, BOOST)[col]]
                scale = ax.imshow(image, vmin=-.20, vmax=1, cmap="viridis", interpolation="nearest")
                ax.contour(gap, levels=[.5], colors="#F7FAFC", linewidths=.8)
            else:
                label = "Change in absolute error"
                ax.set_facecolor("#E8EEF0")
                ax.imshow(np.full(gain_grid.shape, .85), cmap="gray", vmin=0, vmax=1, alpha=.32)
                gain_scale = ax.imshow(np.ma.masked_where(~common, gain_grid), cmap=difference_cmap,
                                       norm=TwoSlopeNorm(vmin=-.10, vcenter=0, vmax=.10),
                                       interpolation="nearest")
                ax.contour(gap, levels=[.5], colors="#657883", linewidths=.65)
            if row_index == 0:
                ax.set_title(label, fontsize=10.5, color=DARK, weight="bold", pad=8)
        y = axes[0].get_position().y0 + axes[0].get_position().height * .54
        fig.text(.055, y, f"{day}\nRMSE\n{baseline:.5f} →\n{boosted:.5f}", va="center",
                 color=DARK, fontsize=10, linespacing=1.55)
    cax1 = fig.add_axes([.18, .110, .494, .014])
    cax2 = fig.add_axes([.775, .110, .168, .014])
    for bar, label in (
        (fig.colorbar(scale, cax=cax1, orientation="horizontal", ticks=[-.2, .1, .4, .7, 1]), "Shared NDVI scale"),
        (fig.colorbar(gain_scale, cax=cax2, orientation="horizontal", ticks=[-.10, 0, .10]),
         "Worse      |      Better"),
    ):
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=9, colors=MUTED)
        bar.set_label(label, fontsize=9, color=MUTED, labelpad=2)
    footer(fig, "Outline = artificial gap. The right column shows adaptive absolute error minus boosting absolute error on paired pixels only.\n"
                "Blue pixels improved and rust pixels worsened. Map examples illustrate the range. Use the all-date plots for the overall claim.")
    return fig, selected


def plot_scorecard(results, report, quality, tile):
    fig = figure("Pixel error, spatial structure and coverage",
                 "Clayton 2025  |  Bold green marks the best displayed score within each mask on the original, unrounded values",
                 size=(13, 8.2))
    grid = fig.add_gridspec(1, 2, left=.052, right=.952, top=.789, bottom=.258, wspace=.14)
    metrics = (
        ("MAE ↓", "mae", 5, False),
        ("RMSE ↓", "rmse", 5, False),
        ("90th-percentile abs. error ↓", "p90", 4, False),
        ("Errors > 0.10 NDVI ↓", "tail", 2, False),
        ("P-bias toward 0", "pbias", 3, False),
        ("NSE ↑", "nse", 4, True),
        ("KGE ↑", "kge", 4, True),
        ("Structural similarity ↑", "ssim", 4, True),
        ("Sharp-transition F1 ↑", "f1", 4, True),
        ("150 m tile-change MAE ↓", "change", 5, False),
        ("Valid prediction coverage ↑", "coverage", 3, True),
    )
    tables = {}
    for col, (pattern, title) in enumerate(PATTERNS.items()):
        ax = fig.add_subplot(grid[0, col])
        ax.set_axis_off()
        ax.set_title(title, loc="left", color=DARK, fontsize=15, fontweight="bold", pad=11)
        official = report["patterns"][pattern]["march_october"]
        tables[pattern] = score = {}
        for name in METHODS:
            pooled = results[pattern]["pooled"][name]
            ndvi = official["ndvi_diagnostics"][name]
            structure = quality[pattern]["methods"][name]
            score[name] = {
                "mae": pooled["mae"], "rmse": pooled["rmse"], "p90": pooled["p90_absolute_error"],
                "tail": pooled["large_error_rate"] * 100,
                "pbias": ndvi["pbias_percent_predicted_minus_observed"], "nse": ndvi["nse"], "kge": ndvi["kge_2009"],
                "ssim": structure["ssim"], "f1": structure["edges"]["0.10"]["f1"],
                "change": tile[pattern]["methods"][name]["mae"], "coverage": official["coverage"]["NDVI"][name] * 100,
            }
        cell_values = []
        winners = []
        for caption, key, decimals, higher in metrics:
            values = [score[name][key] for name in METHODS]
            winner = np.argmax(values) if higher else np.argmin(np.abs(values) if key == "pbias" else values)
            winners.append(int(winner))
            suffix = "%" if key in ("pbias", "tail", "coverage") else ""
            cell_values.append([caption, *[f"{v:.{decimals}f}{suffix}" for v in values]])
        table = ax.table(cellText=cell_values, colLabels=["Metric", "Adaptive", "Ridge", "Boosting"],
                         colWidths=[.445, .185, .185, .185], cellLoc="right", bbox=(0, 0, 1, 1))
        table.auto_set_font_size(False)
        table.set_fontsize(9.15)
        for (row, column), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_linewidth(.8)
            text = cell.get_text()
            text.set_color(DARK)
            if column == 0:
                text.set_ha("left")
            if row == 0:
                cell.set_facecolor("#DCEBF0")
                text.set_fontweight("bold")
            elif column == winners[row - 1] + 1:
                cell.set_facecolor("#DBEEE4")
                text.set_color("#1D5B42")
                text.set_fontweight("bold")
            else:
                cell.set_facecolor("#F1F5F7" if row % 2 else "#FAFCFD")

    stress = report["consecutive_cloud_gaps"]
    ridge_mae = [stress[n]["march_october"]["summary"]["NDVI"][RIDGE]["mae"] for n in ("2", "3")]
    boost_mae = [stress[n]["march_october"]["summary"]["NDVI"][BOOST]["mae"] for n in ("2", "3")]
    fig.text(.055, .207, "Where the leading method changes", size=13, weight="bold", color=DARK)
    fig.text(.055, .171,
             f"2025 consecutive cloud gaps  |  Ridge MAE {ridge_mae[0]:.5f} and {ridge_mae[1]:.5f} vs boosting "
             f"{boost_mae[0]:.5f} and {boost_mae[1]:.5f} for two and three acquisitions.",
             size=10, color=MUTED)
    fig.text(.055, .137,
             "2026 partial-cloud pilot  |  Adaptive RMSE 0.06222 vs boosting 0.06300 on 862 shared pixel-dates.",
             size=10, color=MUTED)
    fig.text(.055, .103,
             "2026 missing-acquisition pilot  |  Landsat-only interpolation RMSE 0.06771 vs boosting 0.07050 on 6,984 shared pixel-dates.",
             size=10, color=MUTED)
    footer(fig, "NSE and RMSE give the same ordering on fixed observed pixels. Tile-change MAE uses common valid tiles across paired dates.\n"
                "Coverage uses each method's valid predictions. Pilot dates, mask donors and limitations are in docs/WORK_STATE.md.")
    return fig, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=SPATIAL / "clayton_recurrent_2005_2025")
    parser.add_argument("--cnn", type=Path, default=SPATIAL / "clayton_cnn_2005_2025")
    parser.add_argument("--output", type=Path, default=SPATIAL / "clayton_boosting_evidence")
    args = parser.parse_args()

    run_manifest = args.run / "run.json"
    cnn_manifest = args.cnn / "run.json"
    report = load_json(run_manifest)
    results, cases = build_data(report, load_json(cnn_manifest), args.run, args.cnn)
    map_figure, selected = plot_maps(results, cases)
    quality = load_json(args.run / "additional_quality.json")["patterns"]
    tile = load_json(args.run / "tile_change.json")["patterns"]
    score_figure, tables = plot_scorecard(results, report, quality, tile)

    figures = {
        "01_paired_error_intervals": plot_intervals(results),
        "02_date_and_greenness": plot_dates_and_greenness(results),
        "03_spatial_error_gain": map_figure,
        "04_metric_scorecard": score_figure,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.output / "STAIR_boosting_evidence.pdf",
                  metadata={"Title": "Evidence for neighborhood boosting in Clayton Landsat gap filling"}) as pdf:
        for name, fig in figures.items():
            fig.savefig(args.output / f"{name}.png", dpi=190, facecolor="white")
            pdf.savefig(fig, dpi=190, facecolor="white")
            plt.close(fig)
    provenance = {
        "reference": "QA-clear Landsat pixels withheld with controlled cloud and stripe masks",
        "archive_sha256": {
            "cnn_run.json": hashlib.sha256(cnn_manifest.read_bytes()).hexdigest(),
            "recurrent_run.json": hashlib.sha256(run_manifest.read_bytes()).hexdigest(),
        },
        "bootstrap": {"unit": "calendar month", "replicates": REPEATS, "seed": SEED},
        "maps": {"min_common_support_fraction": .90, "order": ["largest gain", "smallest gain"],
                 "dates": [row["date"] for row in selected]},
        "field_pilot_source": "docs/WORK_STATE.md#december-6-checkpoint-for-clayton-field-validation",
        "patterns": results,
        "scorecard_values": tables,
    }
    (args.output / "paired_evidence.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    for pattern, values in results.items():
        print(pattern, len(values["dates"]), values["score_support"], values["rmse_date_wins"])
        for baseline, intervals in values["paired_month_block_bootstrap"].items():
            print(baseline, intervals)
    print(f"Saved four figures and evidence data in {args.output}")


if __name__ == "__main__":
    main()
