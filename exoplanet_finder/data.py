"""Access Kepler light curves from MAST and KOI labels from NASA's archive."""

from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import re

import lightkurve as lk
import numpy as np
import pandas as pd
import requests
from astropy import units as u
from astropy.time import Time
from lightkurve import LightCurve

ARCHIVE_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
KOI_COLUMNS = (
    "kepid, kepoi_name, kepler_name, koi_disposition, koi_pdisposition, "
    "koi_period, koi_duration, koi_depth, koi_time0bk"
)


class DataUnavailableError(RuntimeError):
    """Raised when a requested public observation or catalog query is unavailable."""


def normalize_kic_identifier(identifier: str | int) -> tuple[str, int]:
    """Return (MAST search string, integer Kepler ID) for a KIC identifier."""
    raw = str(identifier).strip()
    match = re.fullmatch(r"(?:KIC\s*)?(\d{5,10})", raw, flags=re.IGNORECASE)
    if not match:
        raise ValueError("Enter a Kepler target as a KIC number, for example 11904151.")
    kepid = int(match.group(1))
    return f"KIC {kepid}", kepid


def fetch_kepler_light_curve(identifier: str | int, max_quarters: int = 17):
    """Fetch and combine available Kepler PDCSAP light curves for one target.

    The download is limited to a single target and at most ``max_quarters`` data
    products. Lightkurve's default quality mask is applied at download time.
    Returns a LightCurve with quarter-level normalization to prevent offsets.
    """
    target, _ = normalize_kic_identifier(identifier)
    try:
        Path("data/cache/lightkurve").mkdir(parents=True, exist_ok=True)
        results = lk.search_lightcurve(target, mission="Kepler", author="Kepler")
        if len(results) == 0:
            results = lk.search_lightcurve(target, mission="Kepler")
        if len(results) == 0:
            raise DataUnavailableError(f"No public Kepler light curves were found for {target}.")

        selected = results[: max(1, int(max_quarters))]
        collection = selected.download_all(
            flux_column="pdcsap_flux",
            quality_bitmask="default",
            download_dir="data/cache/lightkurve",
        )
        if collection is None or len(collection) == 0:
            raise DataUnavailableError(f"MAST returned no downloadable light curves for {target}.")

        times: list[np.ndarray] = []
        fluxes: list[np.ndarray] = []
        for segment in collection:
            t = np.asarray(segment.time.value, dtype=float)
            f = np.asarray(segment.flux.value, dtype=float)
            good = np.isfinite(t) & np.isfinite(f) & (f > 0)
            if np.count_nonzero(good) < 20:
                continue
            # Each Kepler quarter has its own instrumental baseline. Normalize
            # before combining; the transit search uses relative flux.
            f = f[good] / np.nanmedian(f[good])
            times.append(t[good])
            fluxes.append(f)

        if not times:
            raise DataUnavailableError(f"The Kepler files for {target} contained no usable measurements.")
        time_values = np.concatenate(times)
        flux_values = np.concatenate(fluxes)
        order = np.argsort(time_values)
        curve = LightCurve(
            # Kepler time is BKJD (BJD - 2454833); TESS uses the different BTJD offset.
            time=Time(time_values[order], format="bkjd", scale="tdb"),
            flux=flux_values[order] * u.dimensionless_unscaled,
        )
        return curve, len(times)
    except DataUnavailableError:
        raise
    except Exception as exc:
        raise DataUnavailableError(
            "Could not retrieve Kepler data from MAST. Check the KIC identifier and network, then try again. "
            f"Details: {exc}"
        ) from exc


def fetch_koi_catalog(target_id: int | None = None) -> tuple[pd.DataFrame, str]:
    """Retrieve current classified KOIs, optionally for one Kepler host."""
    query = f"select {KOI_COLUMNS} from cumulative"
    if target_id is not None:
        query += f" where kepid = {int(target_id)}"
    query += " order by kepid, koi_period"
    try:
        response = requests.get(
            ARCHIVE_TAP,
            params={"query": query, "format": "csv"},
            timeout=(10, 60),
            headers={"User-Agent": "ExoplanetCandidateFinder/0.1 (educational project)"},
        )
        response.raise_for_status()
        frame = pd.read_csv(StringIO(response.text))
        frame.columns = frame.columns.str.lower()
        frame["koi_disposition"] = frame["koi_disposition"].astype(str).str.upper().str.strip()
        frame = frame[frame["koi_disposition"].isin({"CANDIDATE", "CONFIRMED", "FALSE POSITIVE"})].copy()
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return frame, fetched_at
    except Exception as exc:
        raise DataUnavailableError(
            "Could not retrieve KOI labels from the NASA Exoplanet Archive. "
            f"Details: {exc}"
        ) from exc


def fetch_kepler_star_properties(target_id: int) -> tuple[dict | None, str]:
    """Retrieve catalog distance, sky position, and stellar scale for one KIC."""
    query = (
        "select kepid, ra, dec, mass, mass_err1, mass_err2, radius, radius_err1, "
        "radius_err2, dist, dist_err1, dist_err2, teff from keplerstellar "
        f"where kepid = {int(target_id)}"
    )
    try:
        response = requests.get(
            ARCHIVE_TAP,
            params={"query": query, "format": "csv"},
            timeout=(10, 60),
            headers={"User-Agent": "ExoplanetCandidateFinder/0.1 (educational project)"},
        )
        response.raise_for_status()
        frame = pd.read_csv(StringIO(response.text))
        frame.columns = frame.columns.str.lower()
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if frame.empty:
            return None, fetched_at
        row = frame.iloc[0].to_dict()
        properties = {}
        for name, value in row.items():
            if pd.isna(value):
                properties[name] = None
            else:
                try:
                    properties[name] = float(value)
                except (TypeError, ValueError):
                    properties[name] = value
        return properties, fetched_at
    except Exception as exc:
        raise DataUnavailableError(
            "Could not retrieve Kepler stellar properties from the NASA Exoplanet Archive. "
            f"Details: {exc}"
        ) from exc


def save_label_snapshot(frame: pd.DataFrame, fetched_at: str, directory: str | Path = "data/labels") -> Path:
    """Save the catalog snapshot used for a training run, with retrieval date."""
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    date_tag = fetched_at[:10].replace("-", "")
    destination = output_dir / f"kepler_koi_snapshot_{date_tag}.csv"
    frame.to_csv(destination, index=False)
    return destination

