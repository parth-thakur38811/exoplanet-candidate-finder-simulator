"""Light-curve cleaning, normalization, and transit-preserving detrending."""

from __future__ import annotations

import numpy as np
from astropy import units as u
from astropy.time import Time
from lightkurve import LightCurve


def preprocess_light_curve(curve: LightCurve, window_length: int = 401) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return time, normalized flux, and detrended relative flux arrays."""
    clean = curve.remove_nans()
    if len(clean) < 30:
        raise ValueError("This light curve has too few valid measurements to analyze.")
    try:
        clean = clean.remove_outliers(sigma=8, return_mask=False)
    except Exception:
        pass
    clean = clean.normalize()
    time_values = np.asarray(clean.time.value, dtype=float)
    normalized_flux = np.asarray(clean.flux.value, dtype=float)
    valid = np.isfinite(time_values) & np.isfinite(normalized_flux)
    time_values, normalized_flux = time_values[valid], normalized_flux[valid]
    if len(time_values) < 30:
        raise ValueError("This light curve has too few usable points after cleaning.")

    # Use an odd window smaller than the series. Long windows help preserve
    # short transit dips while removing slow trends.
    window = min(int(window_length), len(time_values) - 1)
    if window % 2 == 0:
        window -= 1
    if len(time_values) >= 9:
        window = max(9, window)
    else:
        window = max(3, window)
    if window >= len(time_values):
        window = len(time_values) - 1 if len(time_values) % 2 == 0 else len(time_values) - 2
    window = max(3, window)

    try:
        flattened = clean.flatten(window_length=window, break_tolerance=5, niters=3)
        detrended_flux = np.asarray(flattened.flux.value, dtype=float)
        flat_time = np.asarray(flattened.time.value, dtype=float)
        # Lightkurve may mask points while estimating the trend. Use its
        # returned timestamps and reindex normalized flux onto those points.
        if len(flat_time) != len(time_values) or not np.allclose(flat_time, time_values):
            index = np.searchsorted(time_values, flat_time)
            index = np.clip(index, 0, len(time_values) - 1)
            time_values = flat_time
            normalized_flux = normalized_flux[index]
        else:
            time_values = flat_time
    except Exception:
        detrended_flux = normalized_flux.copy()

    valid = np.isfinite(time_values) & np.isfinite(normalized_flux) & np.isfinite(detrended_flux)
    time_values = time_values[valid]
    normalized_flux = normalized_flux[valid]
    detrended_flux = detrended_flux[valid]
    if not len(time_values):
        raise ValueError("No finite points remained after preprocessing.")
    detrended_flux = detrended_flux / np.nanmedian(detrended_flux)
    return time_values, normalized_flux, detrended_flux


def build_light_curve(time_values: np.ndarray, flux_values: np.ndarray) -> LightCurve:
    """Build a Lightkurve object from numeric BTJD times and relative flux."""
    return LightCurve(
        time=Time(np.asarray(time_values, dtype=float), format="bkjd", scale="tdb"),
        flux=np.asarray(flux_values, dtype=float) * u.dimensionless_unscaled,
    )

