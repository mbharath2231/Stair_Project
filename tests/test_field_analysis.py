import numpy as np

from stair.field_analysis import apply_gap_model, field_summary, hide_field, ndvi_preserving_observed
from stair.ndvi import ndvi


def test_clear_ndvi_is_exact_across_stage_dtypes():
    observed = np.array([[[.4, np.nan]], [[.15, np.nan]]], dtype=np.float32)
    restored = np.array([[[float(observed[0, 0, 0]), .5]], [[float(observed[1, 0, 0]), .1]]])
    values = ndvi_preserving_observed(restored, observed)
    np.testing.assert_array_equal(values[..., 0], ndvi(observed)[..., 0])
    assert np.isfinite(values).all()


def test_field_polygon_excludes_non_crop_island(tmp_path):
    import geopandas as gpd
    from shapely.geometry import Polygon
    from scripts.analyse_field_timeseries import read_fields

    # Six by six Landsat cells, with a two by two tree/pond island removed.
    outer = [(727110, 4640580), (727290, 4640580), (727290, 4640400), (727110, 4640400)]
    hole = [(727170, 4640520), (727230, 4640520), (727230, 4640460), (727170, 4640460)]
    frame = gpd.GeoDataFrame({"field_id": ["large_field"]}, geometry=[Polygon(outer, [hole])], crs="EPSG:32616")
    path = tmp_path / "fields.gpkg"
    frame.to_file(path, layer="fields")
    _, masks = read_fields(path)
    assert masks["large_field"].sum() == 32
    assert not masks["large_field"][2:4, 2:4].any()


def test_fixed_field_mean_requires_full_support():
    field = np.array([[True, True], [False, False]])
    values = np.array([[0.2, np.nan], [0.9, 0.9]])
    summary = field_summary(values, field)
    assert summary["fixed_mean"] is None
    assert summary["available_mean"] == 0.2
    assert summary["coverage"] == 0.5
    values[0, 1] = 0.6
    assert field_summary(values, field)["fixed_mean"] == 0.4


def test_whole_field_and_buffer_are_hidden_in_all_bands():
    truth = np.ones((2, 9, 9))
    mask = np.zeros((9, 9), bool)
    mask[3:6, 3:6] = True
    observed, hidden = hide_field(truth, mask, buffer=2)
    assert hidden.sum() == 49
    assert np.isnan(observed[:, hidden]).all()
    np.testing.assert_array_equal(observed[:, ~hidden], truth[:, ~hidden])


def test_model_cannot_change_clear_pixels_and_invalid_ndvi_uses_fallback():
    adaptive = np.full((2, 2, 2), 0.2)
    missing = np.array([[True, True], [False, False]])

    class Model:
        def predict(self, baseline, reference, day):
            result = np.full_like(baseline, 0.4)
            result[0, 0, 1] = -0.1
            return result

    values, nominal = apply_gap_model(Model(), adaptive, adaptive, "2025-06-01", missing, adaptive)
    assert nominal.sum() == 1
    np.testing.assert_array_equal(values[:, ~missing], adaptive[:, ~missing])
    np.testing.assert_array_equal(values[:, 0, 1], adaptive[:, 0, 1])


def test_hidden_truth_cannot_change_field_restoration():
    from scripts.analyse_field_timeseries import Restorer

    class Model:
        def predict(self, adaptive, reference, day):
            return adaptive + .001

    variation = np.linspace(0, .08, 1600).reshape(40, 40)
    values = np.stack([.4 + variation, .15 - variation / 2])
    day = "2025-06-12"
    images = {"2025-06-01": values - .01, day: values.copy(), "2025-06-22": values + .01}
    field = np.zeros((40, 40), bool); field[15:22, 15:22] = True
    observed, hidden = hide_field(images[day], field)
    restorer = Restorer(images, Model(), Model())
    first, _, info = restorer.run(day, observed)
    images[day][:, hidden] += .5
    masked_again, _ = hide_field(images[day], field)
    second, _, second_info = restorer.run(day, masked_again)
    assert info["reference_date"] != day
    assert day not in info["temporal_dates"]
    assert info["temporal_dates"] == second_info["temporal_dates"]
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
