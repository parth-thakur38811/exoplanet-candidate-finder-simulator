"""Simple, explicitly hypothetical planetary-system geometry helpers."""

from __future__ import annotations

import numpy as np

LOG_SCALE_FLOOR_AU = 0.05
EARTH_MASSES_PER_SOLAR_MASS = 332_946.0
SOLAR_RADIUS_AU = 0.00465047
EARTH_RADIUS_AU = 4.26352e-5


def semimajor_axis_au(period_days: float, stellar_mass_solar: float, planet_mass_earth: float = 0.0) -> float:
    """Derive the two-body semi-major axis from period and total system mass."""
    period_years = float(period_days) / 365.25
    mass = float(stellar_mass_solar) + max(float(planet_mass_earth), 0.0) / EARTH_MASSES_PER_SOLAR_MASS
    if period_years <= 0 or mass <= 0:
        raise ValueError("Period and stellar mass must be positive.")
    return float((mass * period_years**2) ** (1.0 / 3.0))


def keplerian_position_au(planet: dict, stellar_mass_solar: float, simulation_days: float = 0.0) -> tuple[float, float, float]:
    """Return a planet's star-relative position from elliptic Keplerian elements.

    Inclination is measured from the plane of the sky (0° face-on, 90° edge-on).
    The supplied period and masses set the semi-major axis through Kepler's third
    law; eccentric anomaly is solved iteratively so the planet moves faster near
    periapsis, consistent with Kepler's second law.
    """
    period = float(planet["period_days"])
    eccentricity = float(np.clip(planet.get("eccentricity", 0.0), 0.0, 0.95))
    semi_major = semimajor_axis_au(period, stellar_mass_solar, float(planet.get("mass_earth") or 0.0))
    mean_anomaly = (
        np.deg2rad(float(planet.get("mean_anomaly_deg", 0.0)))
        + 2.0 * np.pi * float(simulation_days) / period
    ) % (2.0 * np.pi)
    eccentric_anomaly = mean_anomaly if eccentricity < 0.8 else np.pi
    for _ in range(12):
        residual = eccentric_anomaly - eccentricity * np.sin(eccentric_anomaly) - mean_anomaly
        derivative = 1.0 - eccentricity * np.cos(eccentric_anomaly)
        step = residual / derivative
        eccentric_anomaly -= step
        if abs(step) < 1e-12:
            break

    x_orbit = semi_major * (np.cos(eccentric_anomaly) - eccentricity)
    y_orbit = semi_major * np.sqrt(1.0 - eccentricity**2) * np.sin(eccentric_anomaly)
    inclination = np.deg2rad(float(planet.get("inclination_deg", 0.0)))
    ascending_node = np.deg2rad(float(planet.get("ascending_node_deg", 0.0)))
    periapsis = np.deg2rad(float(planet.get("periapsis_deg", 0.0)))
    cos_i, sin_i = np.cos(inclination), np.sin(inclination)
    cos_node, sin_node = np.cos(ascending_node), np.sin(ascending_node)
    cos_peri, sin_peri = np.cos(periapsis), np.sin(periapsis)

    x = (cos_node * cos_peri - sin_node * sin_peri * cos_i) * x_orbit
    x += (-cos_node * sin_peri - sin_node * cos_peri * cos_i) * y_orbit
    y = (sin_node * cos_peri + cos_node * sin_peri * cos_i) * x_orbit
    y += (-sin_node * sin_peri + cos_node * cos_peri * cos_i) * y_orbit
    z = sin_peri * np.sin(inclination) * x_orbit + cos_peri * np.sin(inclination) * y_orbit
    return float(x), float(y), float(z)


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
    axes = [
        display_radius(
            semimajor_axis_au(period, stellar_mass_solar, mass)
            * (1.0 + float(np.clip(planet.get("eccentricity", 0.0), 0.0, 0.95)))
        )
        for planet, period, mass in valid
    ]
    extent = max(3.0, max(axes, default=1.0) * 1.25)
    x = np.linspace(-extent, extent, grid_size)
    y = np.linspace(-extent, extent, grid_size)
    xx, yy = np.meshgrid(x, y)
    display_r = np.sqrt(xx**2 + yy**2)
    actual_r = LOG_SCALE_FLOOR_AU * np.expm1(display_r)
    angle = np.arctan2(yy, xx)
    actual_x = actual_r * np.cos(angle)
    actual_y = actual_r * np.sin(angle)
    softening = 0.01
    potential = -float(stellar_mass_solar) / np.sqrt(actual_r**2 + softening**2)
    for planet, period, mass_earth in valid:
        if mass_earth <= 0:
            continue
        px, py, pz = keplerian_position_au(planet, stellar_mass_solar, simulation_days)
        distance = np.sqrt((actual_x - px) ** 2 + (actual_y - py) ** 2 + pz**2 + softening**2)
        potential -= (mass_earth / EARTH_MASSES_PER_SOLAR_MASS) / distance
    maximum = max(float(np.nanmax(np.abs(potential))), 1e-12)
    return x, y, potential / maximum

