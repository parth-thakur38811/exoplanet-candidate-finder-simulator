"""Simple, explicitly hypothetical planetary-system geometry helpers."""

from __future__ import annotations

import numpy as np

LOG_SCALE_FLOOR_AU = 0.05
EARTH_MASSES_PER_SOLAR_MASS = 332_946.0


def semimajor_axis_au(period_days: float, stellar_mass_solar: float, planet_mass_earth: float = 0.0) -> float:
    """Estimate a circular orbit's semi-major axis from Kepler's third law."""
    period_years = float(period_days) / 365.25
    mass = float(stellar_mass_solar) + max(float(planet_mass_earth), 0.0) / EARTH_MASSES_PER_SOLAR_MASS
    if period_years <= 0 or mass <= 0:
        raise ValueError("Period and stellar mass must be positive.")
    return float((mass * period_years**2) ** (1.0 / 3.0))


def display_radius(semimajor_au: float) -> float:
    """Map an AU radius to a readable logarithmic plotting radius."""
    return float(np.log1p(max(float(semimajor_au), 0.0) / LOG_SCALE_FLOOR_AU))


def star_position_lightyears(distance_pc: float, ra_degrees: float, dec_degrees: float) -> tuple[float, float, float]:
    """Convert distance and equatorial sky position to an Earth-centered xyz vector."""
    distance_ly = float(distance_pc) * 3.26156
    ra = np.deg2rad(float(ra_degrees))
    dec = np.deg2rad(float(dec_degrees))
    return (
        distance_ly * np.cos(dec) * np.cos(ra),
        distance_ly * np.cos(dec) * np.sin(ra),
        distance_ly * np.sin(dec),
    )


def normalized_potential_mesh(
    stellar_mass_solar: float,
    planets: list[dict],
    simulation_days: float = 0.0,
    grid_size: int = 45,
):
    """Return a normalized Newtonian-potential surface on log-scaled display axes.

    The z values are a visualization aid, not a relativistic spacetime metric.
    The mesh is normalized so its most negative value is -1.
    """
    valid = []
    for planet in planets:
        try:
            period = float(planet["period_days"])
            mass = float(planet.get("mass_earth") or 0.0)
            if period > 0:
                valid.append((planet, period, max(mass, 0.0)))
        except (TypeError, ValueError, KeyError):
            continue
    axes = [display_radius(semimajor_axis_au(period, stellar_mass_solar, mass)) for _, period, mass in valid]
    extent = max(3.0, max(axes, default=1.0) * 1.25)
    x = np.linspace(-extent, extent, grid_size)
    y = np.linspace(-extent, extent, grid_size)
    xx, yy = np.meshgrid(x, y)
    display_r = np.sqrt(xx**2 + yy**2)
    actual_r = LOG_SCALE_FLOOR_AU * np.expm1(display_r)
    angle = np.arctan2(yy, xx)
    actual_x = actual_r * np.cos(angle)
    actual_y = actual_r * np.sin(angle)
    softening = 0.025
    potential = -float(stellar_mass_solar) / np.sqrt(actual_r**2 + softening**2)
    for _, period, mass_earth in valid:
        if mass_earth <= 0:
            continue
        radius_au = semimajor_axis_au(period, stellar_mass_solar, mass_earth)
        phase = 2.0 * np.pi * float(simulation_days) / period
        px, py = radius_au * np.cos(phase), radius_au * np.sin(phase)
        distance = np.sqrt((actual_x - px) ** 2 + (actual_y - py) ** 2 + softening**2)
        potential -= (mass_earth / EARTH_MASSES_PER_SOLAR_MASS) / distance
    maximum = max(float(np.nanmax(np.abs(potential))), 1e-12)
    return x, y, potential / maximum

