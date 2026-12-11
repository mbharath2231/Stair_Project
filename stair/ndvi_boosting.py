"""Learn NDVI residuals relative to an out-of-year Landsat ridge estimate."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .history_model import REFLECTANCE_SCALES
from .ndvi import ndvi
from .nonlinear_spatial import BASE_COLUMNS


def ndvi_rows(reflectance):
    return ndvi(reflectance.T[:, None, :]).ravel()


def ridge_training_targets(features, residuals, weights, season_lengths):
    """Hold each season out of the ridge fit used to create its residual labels."""
    base = features[:, :2].astype(float) * REFLECTANCE_SCALES[:2]
    observed = ndvi_rows(base + residuals)
    rows = np.column_stack((np.ones(len(features)), features[:, :BASE_COLUMNS]))
    spans = [slice(a, b) for a, b in zip(np.r_[0, np.cumsum(season_lengths)[:-1]], np.cumsum(season_lengths))]
    if len(spans) < 2 or spans[-1].stop != len(rows):
        raise ValueError("Ridge residual labels require at least two disjoint, complete seasons")
    gram, covariance, mass = [], [], []
    for span in spans:
        weighted = rows[span] * weights[span, None]
        gram.append(weighted.T @ rows[span])
        covariance.append(weighted.T @ residuals[span])
        mass.append(weights[span].sum())
    total_gram, total_cov, total_mass = np.sum(gram, axis=0), np.sum(covariance, axis=0), sum(mass)
    penalty = np.eye(rows.shape[1]) * .001
    penalty[0, 0] = 0
    anchor = np.full(len(features), np.nan)
    for index, span in enumerate(spans):
        outside_mass = total_mass - mass[index]
        coefficients = np.linalg.solve((total_gram - gram[index]) / outside_mass + penalty,
                                       (total_cov - covariance[index]) / outside_mass)
        prediction = ndvi_rows(base[span] + rows[span] @ coefficients)
        anchor[span] = np.where(np.isfinite(prediction), prediction, ndvi_rows(base[span]))
    return anchor, observed


def ndvi_features(features, ridge_ndvi, spatial):
    values = features if spatial else features[:, :BASE_COLUMNS]
    return np.column_stack((values, ridge_ndvi)).astype(np.float32)


@dataclass
class NDVIResidualModel:
    estimator: object
    spatial: bool

    def residual(self, features, ridge_ndvi):
        predictors = ndvi_features(features, ridge_ndvi, self.spatial)
        valid = np.isfinite(predictors).all(axis=1)
        delta = np.zeros(len(predictors))
        if valid.any():
            delta[valid] = self.estimator.predict(predictors[valid])
        return delta


def fit_residual_model(features, ridge_ndvi, observed_ndvi, weights, *, spatial):
    from sklearn.ensemble import HistGradientBoostingRegressor

    predictors = ndvi_features(features, ridge_ndvi, spatial)
    valid = np.isfinite(predictors).all(axis=1) & np.isfinite(observed_ndvi)
    if not valid.any():
        raise ValueError("No valid NDVI residual training rows")
    tree = HistGradientBoostingRegressor(max_iter=75, max_leaf_nodes=23, learning_rate=.08,
                                         min_samples_leaf=120, max_bins=63, l2_regularization=2,
                                         early_stopping=False, random_state=2024)
    w = weights[valid]
    tree.fit(predictors[valid], (observed_ndvi - ridge_ndvi)[valid],
             sample_weight=w * (len(w) / w.sum()))
    return NDVIResidualModel(tree, spatial)
