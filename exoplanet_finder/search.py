"""Periodic transit search using Astropy's Box Least Squares implementation."""

from __future__ import annotations

import numpy as np
from astropy.timeseries import BoxLeastSquares


def robust_scatter(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    scatter = 1.4826 * np.nanmedian(np.abs(values - median))
    if not np.isfinite(scatter) or scatter <= 0:
        scatter = np.nanstd(values)
    return float(scatter if np.isfinite(scatter) and scatter > 0 else 1e-8)


def search_transits(
    time_values: np.ndarray,
    flux_values: np.ndarray,
    min_period: float = 0.5,
    max_period: float = 20.0,
    max_candidates: int = 8,
    grid_size: int = 5000,
) -> tuple[list[dict], tuple[np.ndarray, np.ndarray]]:
    """Run BLS and return diverse top peaks plus the periodogram arrays."""
    t = np.asarray(time_values, dtype=float)
    y = np.asarray(flux_values, dtype=float)
    good = np.isfinite(t) & np.isfinite(y)
    t, y = t[good], y[good]
    if len(t) < 100:
        raise ValueError("At least 100 valid measurements are needed for a useful transit search.")
    order = np.argsort(t)
    t, y = t[order], y[order]
    baseline = float(np.ptp(t))
    upper_period = min(float(max_period), baseline / 2.1)
    lower_period = float(min_period)
    if not np.isfinite(upper_period) or upper_period <= lower_period:
        raise ValueError("The selected period range is too wide for this light curve. Reduce the maximum period.")

    periods = np.linspace(lower_period, upper_period, max(1000, int(grid_size)))
    durations = np.array([0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 18]) / 24.0
    # Astropy requires every tested duration to be shorter than the smallest
    # searched period, not just shorter than the upper bound.
    durations = durations[durations < lower_period]
    if not len(durations):
        durations = np.array([min(0.02, upper_period / 10.0)])
    result = BoxLeastSquares(t, y).power(periods, durations, objective="snr")
    power = np.asarray(result.power, dtype=float)
    finite = np.isfinite(power)
    if not finite.any():
        raise ValueError("The transit search did not return any finite period scores.")
    order_power = np.argsort(np.where(finite, power, -np.inf))[::-1]
    scatter = robust_scatter(y)
    max_power = float(np.nanmax(power[finite]))
    cadence = float(np.median(np.diff(t)))
    candidates: list[dict] = []
    for idx in order_power:
        if not finite[idx]:
            continue
        period = float(result.period[idx])
        if any(abs(np.log(period / item["period_days"])) < 0.025 for item in candidates):
            continue
        depth = float(np.asarray(result.depth)[idx])
        duration = float(np.asarray(result.duration)[idx])
        epoch = float(np.asarray(result.transit_time)[idx])
        snr = max(0.0, depth) / scatter * np.sqrt(max(1.0, duration / max(cadence, 1e-6)))
        relative_power = float(np.clip(power[idx] / max(max_power, 1e-12), 0.0, 1.0))
        observed_events = baseline / period
        coverage_factor = float(np.clip(observed_events / 3.0, 0.0, 1.0))
        rank_score = 100.0 * (0.85 * relative_power + 0.15 * coverage_factor)
        candidates.append(
            {
                "period_days": period,
                "duration_hours": duration * 24.0,
                "depth_ppm": depth * 1_000_000.0,
                "epoch_bkjd": epoch,
                "bls_power": float(power[idx]),
                "snr": float(snr),
                "observed_events_estimate": float(observed_events),
                "score": float(np.clip(rank_score, 0, 100)),
            }
        )
        if len(candidates) >= max_candidates:
            break
    return candidates, (np.asarray(result.period, dtype=float), power)

