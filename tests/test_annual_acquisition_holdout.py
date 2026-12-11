import numpy as np

from scripts.complete_clear_chip_holdout import recover
from scripts.evaluate_cloud_replay_modis import add_adjustment
from scripts.evaluate_landsat_blend import fit_weights
from scripts.review_cloud_mask_holdout import paired_support, score
from scripts.run_annual_acquisition_holdout import select_year
from scripts.run_cloudy_acquisition_density import choose_cases


def test_exact_three_retains_complete_dates_and_adds_partial_truth():
    first_field = np.array([[True, True, True], [False, False, False]])
    fields = {"L01": first_field, "L02": ~first_field}
    full = np.full((2, 2, 3), 0.2)
    partial = full.copy()
    partial[:, :, 0] = np.nan
    images = {
        "2020-04-01": partial,
        "2020-04-09": full,
        "2020-04-17": partial,
        "2020-04-25": full,
        "2020-05-03": partial,
    }

    original, _ = select_year(images, 2020, fields, set())
    cases, audit = select_year(images, 2020, fields, set(), exact_three=True)

    assert len(original) == 2
    assert audit["selected_dates"] == 3
    assert audit["complete_field_truth_candidates"] == 2
    assert {case["date"] for case in cases if not case["partial_truth"]} == {"2020-04-09", "2020-04-25"}
    assert sum(case["partial_truth"] for case in cases) == 1
    withheld = {case["date"] for case in cases}
    assert all(case["expected_reference_date"] not in withheld for case in cases)


def test_clear_chip_selection_uses_three_scoreable_references_when_possible():
    fields = {"chip": np.ones((2, 3), dtype=bool)}
    clear = np.full((2, 2, 3), .2)
    partial = clear.copy()
    partial[:, :, 0] = np.nan
    images = {
        "2020-04-01": clear,
        "2020-04-09": clear,
        "2020-04-17": partial,
        "2020-04-25": clear,
        "2020-05-03": partial,
    }

    cases, audit = select_year(images, 2020, fields, set(), exact_three=True, prefer_complete_chip=True)

    assert audit["complete_field_truth_candidates"] == 3
    assert [case["date"] for case in cases] == ["2020-04-09", "2020-04-17", "2020-04-25"]
    assert all(case["two_sided_truth_pixels"]["chip"] > 0 for case in cases)


def test_cloud_cohort_fills_triplet_without_counting_clear_mosaic_overlap():
    first = np.zeros((2, 10), dtype=bool)
    first[0] = True
    fields = {"L01": first, "L02": ~first}
    images, flags = {}, {}
    for offset, missing in enumerate((3, 4, 8, 9, 1, 0), start=1):
        day = f"2020-05-{offset * 4:02d}"
        images[day] = np.full((2, 2, 10), 0.2)
        images[day][:, :, :missing] = np.nan
        qa = np.zeros((2, 2, 10), dtype=bool)
        qa[0, :, :missing + 1] = True
        qa[1, :, :missing] = True
        flags[day] = qa
    audit = {}
    cases = choose_cases(images, fields, flags, set(), cloud_band=(.20, .60), candidate_audit=audit)
    assert audit == {"cloudy_candidates": 5, "moderate_candidates": 2}
    assert [c["cloud_class"] for c in cases] == ["moderate", "moderate", "lighter"]
    assert [c["cloud_shadow_fraction"] for c in cases] == [.3, .4, .1]
    assert all(c["chip_shadow_pixels"] == 0 for c in cases)


def test_original_cloud_mask_scores_only_visible_pixels_shared_by_all_models():
    observed = np.array([[.50, np.nan, np.nan], [.60, .40, np.nan]])
    predictions = {
        "ridge": np.array([[.75, .99, .99], [.10, .50, .99]]),
        "boosting": np.array([[.25, .99, .99], [np.nan, .30, .99]]),
    }
    qa = np.array([[0, 1, 2], [0, 0, 0]])

    common, status = paired_support(observed, predictions, qa)

    np.testing.assert_array_equal(status, [[1, 2, 3], [4, 1, 0]])
    np.testing.assert_array_equal(common, [[True, False, False], [False, True, False]])
    for predicted in predictions.values():
        result = score(observed, predicted, common)
        assert result["matched_pixels"] == 2
        np.testing.assert_allclose(result["rmse"], np.sqrt((.25**2 + .10**2) / 2))


def test_ndvi_blend_weights_are_convex_and_balance_acquisitions():
    small_scene = np.array([[0.4, -0.5, 0.3]])
    large_scene = np.tile([[0.4, -0.3, 0.1]], (12, 1))
    weights = fit_weights([small_scene, large_scene], (1, 2))

    np.testing.assert_allclose(weights, [0, .35, .65], atol=1e-7)
    assert np.all(weights >= 0)
    assert weights.sum() == 1


def test_modis_adjustment_preserves_the_baseline_where_the_coarse_signal_is_missing():
    landsat = np.array([.60, .45, np.nan, .98])
    adjustment = np.array([.20, np.nan, .25, .20])
    got = add_adjustment(landsat, adjustment, .75)

    np.testing.assert_allclose(got, [.75, .45, np.nan, 1.], equal_nan=True)


def test_gap_recovery_uses_ranked_landsat_sources_and_skips_the_target_itself():
    dates = ["2020-03-01", "2020-05-15", "2020-06-20", "2020-07-01", "2020-07-16", "2020-08-15"]
    bands = np.full((len(dates), 2, 1, 7), np.nan)
    for index, pixels in enumerate(([4], [1], [0, 1, 2], [6], [0], [1, 3])):
        for pixel in pixels:
            bands[index, :, 0, pixel] = [.4, .1]
    missing = np.array([[True, True, True, True, True, False, True]])

    prediction, origin, ages = recover(bands, dates, "2020-07-01", missing)

    np.testing.assert_array_equal(origin, [[1, 2, 3, 4, 5, 0, 6]])
    np.testing.assert_allclose(prediction, [[.6, .6, .6, .6, .6, np.nan, np.nan]], equal_nan=True)
    np.testing.assert_allclose(ages, [[15, 45, 11, 45, 122, np.nan, np.nan]], equal_nan=True)
