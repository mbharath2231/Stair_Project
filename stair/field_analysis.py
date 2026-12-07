"""Fixed-footprint field summaries and gap-only model application."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation

from .ndvi import ndvi


def ndvi_preserving_observed(restored, observed):
    """Retain observed NDVI exactly across float32/float64 reflectance stages."""
    original = ndvi(observed)
    return np.where(np.isfinite(original), original, ndvi(restored))


def field_summary(values, mask):
    """Keep the primary mean missing until the entire fixed field is supported."""
    selected = np.asarray(values)[mask]
    count = int(np.isfinite(selected).sum())
    if not selected.size:
        raise ValueError("A field must contain at least one grid cell")
    return {"field_pixels": int(selected.size), "valid_pixels": count,
            "coverage": count / selected.size,
            "fixed_mean": float(selected.mean()) if count == selected.size else None,
            "available_mean": float(np.nanmean(selected)) if count else None}


def hide_field(truth, mask, *, buffer=2):
    if buffer < 0:
        raise ValueError("The holdout buffer cannot be negative")
    hidden = binary_dilation(mask, structure=np.ones((3, 3)), iterations=buffer) if buffer else mask.copy()
    return np.where(hidden[None], np.nan, truth), hidden


def apply_gap_model(model, adaptive, reference, day, missing, fallback):
    """Use physically valid model NDVI on gaps; retain an explicit fallback elsewhere.

    Origin codes: 0 unresolved, 1 observation, 2 nominal learner,
    3 ridge fallback, 4 adaptive fallback. The caller assigns fallback origin.
    """
    result = fallback.copy()
    predicted = (model.predict(adaptive, reference, day) if reference is not None
                 else np.full_like(adaptive, np.nan))
    nominal = missing & np.isfinite(ndvi(predicted)[0])
    result[:, nominal] = predicted[:, nominal]
    if not np.array_equal(result[:, ~missing], adaptive[:, ~missing], equal_nan=True):
        raise RuntimeError("A model changed an allowed target observation")
    return result, nominal
