"""Interactive Kepler exoplanet transit candidate finder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from exoplanet_finder.data import (
    DataUnavailableError,
    fetch_kepler_light_curve,
    fetch_koi_catalog,
    fetch_kepler_star_properties,
    normalize_kic_identifier,
)
from exoplanet_finder.model import load_trained_model, score_candidates
from exoplanet_finder.preprocessing import preprocess_light_curve
from exoplanet_finder.search import search_transits
from exoplanet_finder.system import normalized_potential_mesh, semimajor_axis_au, star_position_lightyears
from exoplanet_finder.viewer import orbital_viewer_html

st.set_page_config(page_title="Kepler Candidate Finder", page_icon="✦", layout="wide")

st.markdown(
    """
    <style>
      html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; color:#000 !important; }
      .stApp { background:#fff; color:#000 !important; }
      .stApp p, .stApp label, .stApp span, .stApp small, .stApp [data-testid="stCaptionContainer"] *,
      .stApp [data-testid="stMarkdownContainer"] *, .stApp [data-testid="stAlert"] * { color:#000 !important; }
      .stApp [data-testid="stAlert"] { background:#fff !important; border:1px solid #000 !important; }
      h1, h2, h3 { color:#000 !important; letter-spacing:-.02em; }
      h1 { font-size:2.2rem !important; font-weight:600 !important; }
      [data-testid="stSidebar"] { background:#fff; border-right:1px solid #e5e7eb; }
      [data-testid="stSidebar"] .block-container { padding:1.25rem 1rem 1.5rem; }
      [data-testid="stSidebar"] h3 { font-size:1.3rem !important; font-weight:650 !important; margin-bottom:1rem !important; }
      [data-testid="stMetric"] { background:#fff; border:1px solid #000; padding:12px 15px; border-radius:3px; }
      [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color:#000 !important; }
      [role="gridcell"], [role="columnheader"], [data-baseweb="tag"] { color:#000 !important; }
      .eyebrow, .muted { color:#000 !important; font-size:12px; letter-spacing:.04em; }
      .notice { background:#fff; border:1px solid #000; border-radius:3px; padding:16px 18px; color:#000; }
      .tag { display:inline-block; padding:4px 8px; border:1px solid #000; border-radius:3px; color:#000 !important; font-size:12px; }
      div[data-testid="stForm"] {
        border:1px solid #e1e5eb !important; border-radius:12px; background:#fafbfc;
        padding:1rem .9rem .9rem !important; margin-top:.85rem;
      }
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { font-size:.84rem; font-weight:550; }
      [data-testid="stSidebar"] [data-testid="stSlider"] { padding-top:.15rem; }
      .stButton>button, .stFormSubmitButton>button {
        min-height:2.6rem; border-radius:3px; border:1px solid #000;
        background:#fff !important; color:#000 !important; font-weight:600;
      }
      .stButton>button:hover, .stFormSubmitButton>button:hover,
      .stButton>button:hover *, .stFormSubmitButton>button:hover * {
        border-color:#000 !important; background:#000 !important; color:#fff !important;
      }
      /* White, high-contrast fields with black text. */
      .stApp [data-testid="stTextInput"] input,
      .stApp [data-testid="stNumberInput"] input,
      .stApp [data-baseweb="input"] input,
      .stApp [data-baseweb="base-input"] input,
      .stApp input, .stApp textarea {
        color:#111827 !important; background-color:#fff !important; caret-color:#111827 !important;
      }
      .stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"] {
        border:1px solid #c7cdd6 !important; border-radius:8px !important; background:#fff !important;
      }
      .stApp [data-baseweb="input"]:focus-within, .stApp [data-baseweb="base-input"]:focus-within {
        border-color:#111827 !important; box-shadow:0 0 0 2px rgba(17,24,39,.10) !important;
      }
      .stApp [data-baseweb="select"] > div {
        color:#111827 !important; background:#fff !important; border:1px solid #c7cdd6 !important;
        border-radius:8px !important;
      }
      .stApp [data-baseweb="select"] *, .stApp [data-baseweb="popover"] *,
      .stApp [data-baseweb="menu"] *, .stApp [role="listbox"] *, .stApp [role="option"] * {
        color:#111827 !important;
      }
      .stApp [data-baseweb="popover"], .stApp [data-baseweb="menu"],
      .stApp [role="listbox"], .stApp [role="option"] { background:#fff !important; }
      .stApp [data-baseweb="select"] svg { fill:#111827 !important; }
      .stApp [data-testid="stNumberInput"] button {
        color:#111827 !important; background:#fff !important; border:0 !important;
      }
      .stApp [data-testid="stNumberInput"] button:hover { color:#111827 !important; background:#f0f2f5 !important; }
      .system-row { padding:.2rem 0; border-bottom:1px solid #d5d5d5; }
      hr { border-color:#000; }
    </style>
    """,
    unsafe_allow_html=True,
)

DEMO_TARGETS = {
    "Kepler-10 · KIC 11904151": "11904151",
    "Kepler-22 · KIC 10593626": "10593626",
    "Kepler-62 · KIC 9002278": "9002278",
    "Kepler-186 · KIC 8120608": "8120608",
    "Kepler-452 · KIC 8311864": "8311864",
}

PLANET_APPEARANCES = ("Mars", "Neptune", "Lava world")


def update_demo_target():
    """Copy the selected demo's KIC into the editable target field."""
    choice = st.session_state.get("demo_target")
    if choice in DEMO_TARGETS:
        st.session_state["typed_kic"] = DEMO_TARGETS[choice]


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def cached_light_curve(kic: str, quarters: int):
    curve, segments = fetch_kepler_light_curve(kic, max_quarters=quarters)
    time_values, normalized, detrended = preprocess_light_curve(curve)
    return time_values, normalized, detrended, segments


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def cached_transit_search(time_values, flux_values, min_period: float, max_period: float):
    """Avoid rerunning the expensive BLS scan for edits to the system builder."""
    return search_transits(time_values, flux_values, min_period=min_period, max_period=max_period)


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def cached_target_labels(kepid: int):
    return fetch_koi_catalog(kepid)


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def cached_star_properties(kepid: int):
    return fetch_kepler_star_properties(kepid)


def make_light_curve_figure(time_values, flux_values, candidates):
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=time_values,
            y=(flux_values - 1.0) * 1000.0,
            mode="markers",
            marker={"size": 3, "color": "#637887", "opacity": 0.7},
            name="Detrended flux",
            hovertemplate="BKJD %{x:.3f}<br>Relative flux %{y:.2f} ppt<extra></extra>",
        )
    )
    if candidates:
        best = candidates[0]
        phase = ((time_values - best["epoch_bkjd"] + best["period_days"] / 2) % best["period_days"]) / best["period_days"] - 0.5
        in_transit = np.abs(phase) < best["duration_hours"] / (48.0 * best["period_days"])
        fig.add_trace(
            go.Scattergl(
                x=time_values[in_transit],
                y=(flux_values[in_transit] - 1.0) * 1000.0,
                mode="markers",
                marker={"size": 5, "color": "#c65d30"},
                name="Top signal windows",
                hovertemplate="BKJD %{x:.3f}<br>Relative flux %{y:.2f} ppt<extra></extra>",
            )
        )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=360,
        margin={"l": 12, "r": 12, "t": 20, "b": 10},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        xaxis_title="Time (BKJD)",
        yaxis_title="Relative brightness (ppt)",
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="#e4e9ed", zerolinecolor="#cbd4da")
    fig.update_yaxes(gridcolor="#e4e9ed", zerolinecolor="#cbd4da")
    return fig


def make_periodogram_figure(periods, powers, selected_period):
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=periods, y=powers, mode="lines", line={"color": "#355e78", "width": 1}, name="BLS power"))
    fig.add_vline(x=selected_period, line_color="#c65d30", line_dash="dash", annotation_text="Selected")
    fig.update_layout(
        template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        height=280, margin={"l": 12, "r": 12, "t": 16, "b": 8},
        xaxis_title="Period (days)", yaxis_title="BLS signal-to-noise score",
    )
    fig.update_xaxes(gridcolor="#e4e9ed")
    fig.update_yaxes(gridcolor="#e4e9ed")
    return fig


def make_fold_figure(time_values, flux_values, candidate, zoom=False):
    period, epoch = candidate["period_days"], candidate["epoch_bkjd"]
    phase = ((time_values - epoch + period / 2) % period) / period - 0.5
    order = np.argsort(phase)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=phase[order], y=(flux_values[order] - 1.0) * 1000.0,
        mode="markers", marker={"size": 4, "color": "#355e78", "opacity": 0.55}, name="Folded measurements",
        hovertemplate="Phase %{x:.4f}<br>Relative flux %{y:.2f} ppt<extra></extra>",
    ))
    fig.add_vrect(x0=-candidate["duration_hours"] / (48 * period), x1=candidate["duration_hours"] / (48 * period), fillcolor="#dfe9ee", opacity=0.55, line_width=0)
    if zoom:
        half_width = max(candidate["duration_hours"] / (24 * period) * 3, 0.015)
        fig.update_xaxes(range=[-half_width, half_width])
    fig.update_layout(
        template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        height=300, margin={"l": 12, "r": 12, "t": 16, "b": 8},
        xaxis_title="Orbital phase (transit centered at 0)", yaxis_title="Relative brightness (ppt)",
    )
    fig.update_xaxes(gridcolor="#e4e9ed")
    fig.update_yaxes(gridcolor="#e4e9ed")
    return fig


def make_galaxy_figure(position, progress):
    x, y, z = position
    fig = go.Figure()
    rng = np.random.default_rng(41)
    distance = max(float(np.sqrt(x * x + y * y + z * z)), 1.0)
    extent = distance * 1.15
    fig.add_trace(go.Scatter3d(
        x=rng.uniform(-extent, extent, 320), y=rng.uniform(-extent, extent, 320),
        z=rng.uniform(-extent, extent, 320), mode="markers",
        marker={"size": rng.uniform(1.0, 2.5, 320), "color": "#ffffff", "opacity": 0.85},
        name="Background stars", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter3d(
        x=[0, x], y=[0, y], z=[0, z], mode="lines",
        line={"color": "#9aaab4", "width": 4}, name="Earth to target", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter3d(
        x=[0, x], y=[0, y], z=[0, z], mode="markers+text",
        marker={"size": [7, 9], "color": ["#355e78", "#c65d30"]},
        text=["Earth", "Host star"], textposition="top center", name="Reference points",
        customdata=[[0.0], [distance]],
        hovertemplate="%{text}<br>Distance: %{customdata[0]:.2f} ly<extra></extra>",
    ))
    fig.add_trace(go.Scatter3d(
        x=[x * progress], y=[y * progress], z=[z * progress], mode="markers+text",
        marker={"size": 6, "color": "#6c8f69", "symbol": "diamond"},
        text=["Navigator"], textposition="bottom center", name="Travel position",
        hovertemplate=f"Travel progress: {progress:.0%}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000",
        height=430, margin={"l": 0, "r": 0, "t": 10, "b": 0},
        legend={"orientation": "h", "y": 1.02, "x": 0},
        scene={
            "bgcolor": "#000000",
            "xaxis_title": "x (ly)", "yaxis_title": "y (ly)", "zaxis_title": "z (ly)",
            "aspectmode": "data",
            "xaxis": {"gridcolor": "#293240", "backgroundcolor": "#000000", "color": "#ffffff"},
            "yaxis": {"gridcolor": "#293240", "backgroundcolor": "#000000", "color": "#ffffff"},
            "zaxis": {"gridcolor": "#293240", "backgroundcolor": "#000000", "color": "#ffffff"},
        },
        font={"color": "#ffffff"},
    )
    return fig


def _number(properties, key):
    try:
        value = float(properties.get(key)) if properties else np.nan
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def make_gravity_mesh_figure(stellar_mass, planets, simulation_days):
    x, y, potential = normalized_potential_mesh(stellar_mass, planets, simulation_days)
    fig = go.Figure(data=[go.Surface(
        x=x, y=y, z=potential, colorscale=[[0, "#06152f"], [0.45, "#0752aa"], [0.75, "#05b8e7"], [1, "#ff9c28"]], showscale=False,
        hovertemplate="Log-scaled x %{x:.2f}<br>Log-scaled y %{y:.2f}<br>Normalized potential %{z:.3f}<extra></extra>",
    )])
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000",
        height=430, margin={"l": 0, "r": 0, "t": 10, "b": 0},
        scene={
            "bgcolor": "#000000",
            "xaxis_title": "log-scaled orbital x", "yaxis_title": "log-scaled orbital y",
            "zaxis_title": "normalized potential",
            "xaxis": {"gridcolor": "#293240", "backgroundcolor": "#000000", "color": "#ffffff"},
            "yaxis": {"gridcolor": "#293240", "backgroundcolor": "#000000", "color": "#ffffff"},
            "zaxis": {"gridcolor": "#293240", "backgroundcolor": "#000000", "color": "#ffffff"},
        },
        font={"color": "#ffffff"},
    )
    return fig


def add_planet_hypothesis(storage_key, candidate_period):
    """Add a complete, editable planet row with usable starting values."""
    rows = st.session_state.get(storage_key, [])
    next_id = int(st.session_state.get(f"{storage_key}_next_id", 1))
    previous_period = float(candidate_period)
    if rows:
        last = rows[-1]
        row_id = last["id"]
        period_unit = st.session_state.get(
            f"{storage_key}_{row_id}_period_unit", last.get("period_unit", "days")
        )
        fallback_period = float(last.get("period_days", candidate_period))
        if period_unit == "years":
            fallback_period /= 365.25
        period_value = float(st.session_state.get(
            f"{storage_key}_{row_id}_period_value", fallback_period
        ))
        previous_period = period_value * 365.25 if period_unit == "years" else period_value
    rows.append({
        "id": next_id,
        "name": f"Planet {next_id + 1}",
        "period_days": max(previous_period * 1.5, float(candidate_period) * 1.5),
        "period_unit": "days",
        "mass_earth": 1.0,
        "radius_earth": 1.0,
        "visual_model": "Neptune",
        "inclination_deg": 90.0,
        "eccentricity": 0.0,
        "ascending_node_deg": 0.0,
        "periapsis_deg": 0.0,
        "mean_anomaly_deg": 0.0,
        "axial_tilt_deg": 0.0,
        "rotation_period_hours": 24.0,
    })
    st.session_state[storage_key] = rows
    st.session_state[f"{storage_key}_next_id"] = next_id + 1


def change_period_unit(storage_key, row_id):
    """Keep the period unchanged when its displayed unit switches."""
    period_key = f"{storage_key}_{row_id}_period_value"
    unit_key = f"{storage_key}_{row_id}_period_unit"
    previous_unit_key = f"{storage_key}_{row_id}_previous_period_unit"
    old_unit = st.session_state.get(previous_unit_key, "days")
    new_unit = st.session_state.get(unit_key, "days")
    current_value = float(st.session_state.get(period_key, 1.0))
    period_days = current_value * 365.25 if old_unit == "years" else current_value
    st.session_state[period_key] = period_days / 365.25 if new_unit == "years" else period_days
    st.session_state[previous_unit_key] = new_unit


def remove_planet_hypothesis(storage_key, row_id):
    st.session_state[storage_key] = [
        row for row in st.session_state.get(storage_key, []) if row["id"] != row_id
    ]


@st.fragment
def render_system_builder(target_kic, candidate, chosen_index, star_properties):
    """Keep hypothesis-table edits local to this area and refresh the scene immediately."""
    st.markdown("### Build a hypothetical planetary system")
    st.write("Edit an existing hypothesis or add a fully seeded planet row. Values update the figures when you commit the field.")
    catalog_mass = _number(star_properties, "mass")
    catalog_radius = _number(star_properties, "radius")
    initial_stellar_mass = catalog_mass if catalog_mass and catalog_mass > 0 else 1.0
    initial_host_radius = catalog_radius if catalog_radius and catalog_radius > 0 else 1.0
    if not catalog_mass or catalog_mass <= 0:
        st.caption("Catalog mass is unavailable; 1 M☉ is the editable starting assumption.")
    if not catalog_radius or catalog_radius <= 0:
        st.caption("Catalog radius is unavailable; 1 R☉ is the editable starting assumption.")

    host_mass_key = f"host_mass_{target_kic}"
    host_radius_key = f"host_radius_{target_kic}"
    st.session_state.setdefault(host_mass_key, float(np.clip(initial_stellar_mass, 0.05, 100.0)))
    st.session_state.setdefault(host_radius_key, float(np.clip(initial_host_radius, 0.05, 100.0)))
    host_mass_col, host_radius_col = st.columns(2)
    with host_mass_col:
        stellar_mass = st.number_input(
            "Host-star mass (M☉)", min_value=0.05, max_value=100.0, step=0.05,
            key=host_mass_key,
        )
    with host_radius_col:
        host_radius_solar = st.number_input(
            "Host-star radius (R☉)", min_value=0.05, max_value=100.0, step=0.05,
            key=host_radius_key,
        )
    st.caption("The host star always uses the downloaded Sun model.")

    system_key = f"planet_hypotheses_{target_kic}_{candidate['period_days']:.6f}"
    approximate_radius = np.sqrt(max(candidate["depth_ppm"], 1.0) / 1_000_000.0) * host_radius_solar * 109.076
    if system_key not in st.session_state:
        st.session_state[system_key] = [{
            "id": 0,
            "name": f"Signal #{chosen_index + 1} hypothesis",
            "period_days": float(candidate["period_days"]),
            "period_unit": "days",
            "mass_earth": 1.0,
            "radius_earth": float(np.clip(approximate_radius, 0.1, 30.0)),
            "visual_model": "Neptune",
            "inclination_deg": 90.0,
            "eccentricity": 0.0,
            "ascending_node_deg": 0.0,
            "periapsis_deg": 0.0,
            "mean_anomaly_deg": 90.0,
            "axial_tilt_deg": 0.0,
            "rotation_period_hours": 24.0,
        }]
        st.session_state[f"{system_key}_next_id"] = 1

    st.markdown("#### Hypothesis inputs")
    st.caption("Orbital inclination is measured from the plane of the sky (90° edge-on); axial tilt is the spin-axis angle from the orbital normal. Unknown values are editable assumptions.")
    row_widths = [1.35, 1.25, 0.9, 0.9, 1.2, 0.65]
    header = st.columns(row_widths)
    for column, label in zip(header, ["Object", "Orbital period", "Mass (M⊕)", "Radius (R⊕)", "Appearance", ""]):
        with column:
            st.caption(label)

    planet_rows = []
    rendered_rows = []
    for row in st.session_state[system_key]:
        row_id = row["id"]
        row.setdefault("visual_model", "Neptune")
        row.setdefault("period_unit", "days")
        row.setdefault("inclination_deg", 90.0)
        row.setdefault("eccentricity", 0.0)
        row.setdefault("ascending_node_deg", 0.0)
        row.setdefault("periapsis_deg", 0.0)
        row.setdefault("mean_anomaly_deg", 0.0)
        row.setdefault("axial_tilt_deg", 0.0)
        row.setdefault("rotation_period_hours", 24.0)

        period_key = f"{system_key}_{row_id}_period_value"
        unit_key = f"{system_key}_{row_id}_period_unit"
        previous_unit_key = f"{system_key}_{row_id}_previous_period_unit"
        if unit_key not in st.session_state:
            st.session_state[unit_key] = row["period_unit"]
        if previous_unit_key not in st.session_state:
            st.session_state[previous_unit_key] = st.session_state[unit_key]
        if period_key not in st.session_state:
            unit_scale = 365.25 if st.session_state[unit_key] == "years" else 1.0
            st.session_state[period_key] = float(row["period_days"]) / unit_scale

        fields = st.columns(row_widths)
        with fields[0]:
            name = st.text_input(
                "Object name", value=row["name"], key=f"{system_key}_{row_id}_name",
                label_visibility="collapsed",
            )
        with fields[1]:
            period_input_col, period_unit_col = st.columns([1.5, 1.0])
            with period_unit_col:
                period_unit = st.selectbox(
                    "Period unit", ["days", "years"], key=unit_key,
                    on_change=change_period_unit, args=(system_key, row_id),
                    label_visibility="collapsed",
                )
            period_scale = 365.25 if period_unit == "years" else 1.0
            with period_input_col:
                period_display = st.number_input(
                    "Orbital period", min_value=0.01 / period_scale,
                    max_value=100_000.0 / period_scale,
                    step=0.1 if period_unit == "days" else 0.01,
                    format="%.4f", key=period_key, label_visibility="collapsed",
                )
        period_days = float(period_display) * period_scale
        with fields[2]:
            mass = st.number_input(
                "Planet mass in Earth masses", min_value=0.0, max_value=1_000_000.0,
                value=float(row["mass_earth"]), step=1.0, format="%.3g",
                key=f"{system_key}_{row_id}_mass", label_visibility="collapsed",
            )
        with fields[3]:
            radius = st.number_input(
                "Planet radius in Earth radii", min_value=0.0, max_value=1_000.0,
                value=float(row["radius_earth"]), step=0.1, format="%.3g",
                key=f"{system_key}_{row_id}_radius", label_visibility="collapsed",
            )
        with fields[4]:
            if row_id == 0:
                visual_model = "Neptune"
                st.caption("Neptune · signal")
            else:
                visual_model = st.selectbox(
                    "Planet appearance", PLANET_APPEARANCES,
                    index=PLANET_APPEARANCES.index(row["visual_model"])
                    if row["visual_model"] in PLANET_APPEARANCES else 1,
                    key=f"{system_key}_{row_id}_appearance", label_visibility="collapsed",
                )
        with fields[5]:
            st.button(
                "Remove", key=f"{system_key}_{row_id}_remove",
                on_click=remove_planet_hypothesis, args=(system_key, row_id),
            )

        with st.expander(f"Orbit & spin settings · {name.strip() or f'Planet {row_id + 1}'}", expanded=(row_id == 0)):
            orbit_a, orbit_b, orbit_c = st.columns(3)
            with orbit_a:
                inclination = st.number_input(
                    "Orbital inclination (°)", min_value=0.0, max_value=180.0,
                    value=float(row["inclination_deg"]), step=1.0, format="%.2f",
                    key=f"{system_key}_{row_id}_inclination",
                    help="Measured from the plane of the sky: 0° is face-on and 90° is edge-on.",
                )
            with orbit_b:
                eccentricity = st.number_input(
                    "Eccentricity (e)", min_value=0.0, max_value=0.95,
                    value=float(row["eccentricity"]), step=0.01, format="%.3f",
                    key=f"{system_key}_{row_id}_eccentricity",
                    help="0 is circular; values closer to 1 are more elongated.",
                )
            with orbit_c:
                ascending_node = st.number_input(
                    "Ascending node (Ω, °)", min_value=0.0, max_value=360.0,
                    value=float(row["ascending_node_deg"]), step=1.0, format="%.1f",
                    key=f"{system_key}_{row_id}_ascending_node",
                )
            spin_a, spin_b, spin_c = st.columns(3)
            with spin_a:
                periapsis = st.number_input(
                    "Periapsis argument (ω, °)", min_value=0.0, max_value=360.0,
                    value=float(row["periapsis_deg"]), step=1.0, format="%.1f",
                    key=f"{system_key}_{row_id}_periapsis",
                )
            with spin_b:
                mean_anomaly = st.number_input(
                    "Mean anomaly at epoch (M₀, °)", min_value=0.0, max_value=360.0,
                    value=float(row["mean_anomaly_deg"]), step=1.0, format="%.1f",
                    key=f"{system_key}_{row_id}_mean_anomaly",
                    help="Starting orbital phase measured from periapsis; a circular edge-on transit starts near 90° when ω=0°.",
                )
            with spin_c:
                axial_tilt = st.number_input(
                    "Axial tilt / obliquity (°)", min_value=0.0, max_value=180.0,
                    value=float(row["axial_tilt_deg"]), step=1.0, format="%.2f",
                    key=f"{system_key}_{row_id}_axial_tilt",
                    help="Angle between the spin axis and orbital normal; above 90° indicates retrograde orientation.",
                )
            spin_period_col, _ = st.columns(3)
            with spin_period_col:
                rotation_hours = st.number_input(
                    "Rotation period (hours)", min_value=0.01, max_value=1_000_000.0,
                    value=float(row["rotation_period_hours"]), step=1.0, format="%.3g",
                    key=f"{system_key}_{row_id}_rotation_hours",
                    help="Editable spin-period assumption; a transit period does not determine a planet's rotation.",
                )

        current = {
            "id": row_id, "name": name.strip() or f"Planet {row_id + 1}",
            "period_days": period_days, "period_unit": period_unit,
            "mass_earth": float(mass), "radius_earth": float(radius),
            "visual_model": visual_model, "inclination_deg": float(inclination),
            "eccentricity": float(eccentricity), "ascending_node_deg": float(ascending_node),
            "periapsis_deg": float(periapsis), "mean_anomaly_deg": float(mean_anomaly),
            "axial_tilt_deg": float(axial_tilt),
            "rotation_period_hours": float(rotation_hours),
        }
        rendered_rows.append(current)
        planet_rows.append({
            "name": current["name"], "period_days": current["period_days"],
            "mass_earth": current["mass_earth"], "radius_earth": current["radius_earth"],
            "model": current["visual_model"], "inclination_deg": current["inclination_deg"],
            "eccentricity": current["eccentricity"], "ascending_node_deg": current["ascending_node_deg"],
            "periapsis_deg": current["periapsis_deg"], "mean_anomaly_deg": current["mean_anomaly_deg"],
            "axial_tilt_deg": current["axial_tilt_deg"],
            "rotation_period_hours": current["rotation_period_hours"],
        })
    st.session_state[system_key] = rendered_rows
    st.button(
        "+ Add planet", key=f"{system_key}_add",
        on_click=add_planet_hypothesis, args=(system_key, float(candidate["period_days"])),
    )
    st.caption("New rows start with editable values (1 M⊕, 1 R⊕, and a wider trial orbit).")

    if not planet_rows:
        st.info("Add a planet to begin the simulation.")
        return

    total_planet_mass = sum(row["mass_earth"] for row in planet_rows)
    summary_cols = st.columns(3)
    summary_cols[0].metric("Host star", f"{stellar_mass:.3g} M☉ · {host_radius_solar:.3g} R☉")
    summary_cols[1].metric("Hypothetical planets", str(len(planet_rows)))
    summary_cols[2].metric("Total entered mass", f"{total_planet_mass:.3g} M⊕")
    st.caption("Planet values are assumptions for exploration. The 3D scene uses the latest committed field values.")

    longest_period = max(row["period_days"] for row in planet_rows)
    simulation_max = max(1.0, min(36525.0, longest_period * 2.0))
    time_key = f"simulation_time_{target_kic}_{candidate['period_days']:.6f}"
    st.session_state[time_key] = float(np.clip(st.session_state.get(time_key, 0.0), 0.0, simulation_max))
    simulation_days = st.slider(
        "Starting simulation time (days)", 0.0, float(simulation_max), step=max(float(simulation_max) / 200.0, 0.01),
        key=time_key,
    )
    scale_mode_label = st.radio(
        "Scene scale",
        ["Presentation", "AU orbit spacing", "Full physical scale"],
        horizontal=True,
        help="Presentation compresses orbital distances logarithmically and enlarges bodies. AU orbit spacing keeps distances proportional but enlarges bodies. Full physical scale also uses the entered star and planet radii; planets may be tiny until you zoom in.",
        key=f"orbit_scale_{target_kic}_{candidate['period_days']:.6f}",
    )
    scale_mode = "log" if scale_mode_label == "Presentation" else "linear"
    physical_sizes = scale_mode_label == "Full physical scale"

    st.markdown("#### Orbital view")
    st.caption("The viewer advances automatically. Pause, reset, or change the simulation speed in the scene controls. Orbit periods and spin periods keep their entered ratios; the clock is accelerated for viewing.")
    st.iframe(
        orbital_viewer_html(
            planet_rows, stellar_mass, host_radius_solar, simulation_days,
            scale_mode, physical_sizes,
        ),
        height=590,
        alt="Interactive 3D hypothetical planetary system",
    )
    st.markdown("#### Gravity-well snapshot")
    st.caption("This mesh shows the selected starting time; it does not animate with the 3D viewer clock.")
    potential_fig = make_gravity_mesh_figure(stellar_mass, planet_rows, simulation_days)
    st.plotly_chart(potential_fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})
    orbit_summary = pd.DataFrame([{
        "Object": row["name"],
        "Period (days)": row["period_days"],
        "Period (years)": row["period_days"] / 365.25,
        "Semi-major axis (AU)": semimajor_axis_au(row["period_days"], stellar_mass, row["mass_earth"]),
        "Eccentricity": row["eccentricity"],
        "Orbital inclination (°)": row["inclination_deg"],
        "Mean anomaly at epoch (°)": row["mean_anomaly_deg"],
        "Axial tilt (°)": row["axial_tilt_deg"],
        "Rotation period (hours)": row["rotation_period_hours"],
        "Mass (M⊕)": row["mass_earth"],
        "Radius (R⊕)": row["radius_earth"],
    } for row in planet_rows])
    st.dataframe(
        orbit_summary.style.format({
            "Period (days)": "{:.4f}", "Period (years)": "{:.5f}",
            "Semi-major axis (AU)": "{:.4g}", "Eccentricity": "{:.3f}",
            "Orbital inclination (°)": "{:.2f}", "Mean anomaly at epoch (°)": "{:.1f}",
            "Axial tilt (°)": "{:.2f}",
            "Rotation period (hours)": "{:.3g}", "Mass (M⊕)": "{:.3g}", "Radius (R⊕)": "{:.3g}",
        }),
        hide_index=True, width="stretch",
    )
    st.caption("The orbit path follows an elliptic two-body Keplerian model. Semi-major axes come from the entered period and combined star–planet mass; user-entered eccentricity, inclination, node, and periapsis set the orbit shape and orientation. Presentation mode enlarges bodies and log-scales distances; AU orbit spacing preserves distance ratios while enlarging bodies; full physical scale uses radii in AU and keeps the glow as a visibility marker. The gravity mesh is a normalized Newtonian-potential snapshot, not a relativistic spacetime or multi-planet N-body simulation.")


st.markdown('<div class="eyebrow">KEPLER DATA · TRANSIT SEARCH</div>', unsafe_allow_html=True)
st.title("Exoplanet Candidate Finder")
st.markdown('<p class="muted">Explore stellar light curves, surface repeating dips, and inspect ranked signals.</p>', unsafe_allow_html=True)
st.markdown('<span class="tag">Research triage only · candidates are not discoveries</span>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Target")
    st.selectbox(
        "Demo Kepler target",
        ["Choose a demo target…", *DEMO_TARGETS.keys()],
        key="demo_target",
        on_change=update_demo_target,
    )
    with st.form("target_form"):
        typed_kic = st.text_input("Or enter a KIC identifier", key="typed_kic", placeholder="11904151")
        quarters = st.slider(
            "Maximum Kepler quarters", min_value=1, max_value=17, value=17,
            help="Only products for this one target are downloaded; results are cached locally.",
        )
        st.markdown("**Search range (days)**")
        period_min_col, period_max_col = st.columns(2)
        with period_min_col:
            min_period = st.number_input("Minimum", min_value=0.2, max_value=10.0, value=0.5, step=0.1)
        with period_max_col:
            max_period = st.number_input("Maximum", min_value=1.0, max_value=100.0, value=20.0, step=1.0)
        analyze = st.form_submit_button("Load & analyze", width="stretch")
    if analyze:
        try:
            _, kepid = normalize_kic_identifier(typed_kic)
            st.session_state["target_kic"] = str(kepid)
            st.session_state["quarters"] = quarters
            st.session_state["min_period"] = float(min_period)
            st.session_state["max_period"] = float(max_period)
            st.session_state.pop("load_error", None)
        except ValueError as exc:
            st.session_state["load_error"] = str(exc)
    st.markdown("---")
    st.caption("Measurements: public Kepler PDCSAP light curves from MAST. Catalog labels: NASA Exoplanet Archive.")

if st.session_state.get("load_error"):
    st.error(st.session_state["load_error"])

target_kic = st.session_state.get("target_kic")
if not target_kic:
    st.markdown(
        """
        <div class="notice">
        <b>Start with one Kepler target.</b><br><br>
        Choose a demo star or enter a KIC identifier in the sidebar. The app will load that target's public measurements,
        clean the light curve, search a selected period range, then plot and rank the strongest repeating dips.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

try:
    with st.spinner(f"Retrieving KIC {target_kic} from MAST and searching for periodic dips…"):
        time_values, normalized_flux, detrended_flux, segments = cached_light_curve(
            target_kic, st.session_state.get("quarters", 17)
        )
        candidates, (period_grid, period_power) = cached_transit_search(
            time_values,
            detrended_flux,
            st.session_state.get("min_period", 0.5),
            st.session_state.get("max_period", 20.0),
        )
        model = load_trained_model()
        candidates, scoring_mode = score_candidates(candidates, time_values, detrended_flux, model)
except (DataUnavailableError, ValueError) as exc:
    st.error(str(exc))
    st.info("Try another KIC identifier, choose a period range supported by the data span, or retry later if MAST is unavailable.")
    st.stop()
except Exception as exc:
    st.error(f"Analysis could not be completed: {exc}")
    st.stop()

selected_name = next((name for name, kic in DEMO_TARGETS.items() if kic == target_kic), f"KIC {target_kic}")
try:
    star_properties, properties_fetched_at = cached_star_properties(int(target_kic))
except DataUnavailableError as exc:
    star_properties, properties_fetched_at = None, None
    st.warning(f"Stellar catalog data unavailable. Signal review remains available. {exc}")

st.markdown(f"## {selected_name}")
metric_cols = st.columns(4)
metric_cols[0].metric("Measurements", f"{len(time_values):,}")
metric_cols[1].metric("Data span", f"{np.ptp(time_values):.0f} days")
metric_cols[2].metric("Segments loaded", str(segments))
metric_cols[3].metric("Scoring", "CNN" if model else "BLS baseline")
st.caption(f"{scoring_mode}. Scores rank signals for review; they are not probabilities that a planet exists.")

if not candidates:
    st.info("No distinct BLS peaks were found in the selected period range.")
    st.stop()

st.markdown("### Ranked transit-like signals")
table = pd.DataFrame([
    {
        "Rank": index + 1,
        "Period (days)": row["period_days"],
        "Depth (ppm)": row["depth_ppm"],
        "Duration (hours)": row["duration_hours"],
        "S/N": row["snr"],
        "Score / 100": row["score"],
        "Review status": row["status"],
    }
    for index, row in enumerate(candidates)
])
st.dataframe(
    table.style.format({
        "Period (days)": "{:.5f}", "Depth (ppm)": "{:.1f}", "Duration (hours)": "{:.2f}",
        "S/N": "{:.1f}", "Score / 100": "{:.1f}",
    }), hide_index=True, width="stretch",
)
st.caption("Status labels prioritize review; they are not scientific dispositions.")
choice_labels = [f"#{index + 1} · {row['period_days']:.5f} d · {row['status']}" for index, row in enumerate(candidates)]
chosen_index = st.selectbox("Signal hypothesis to inspect or model", range(len(candidates)), format_func=lambda index: choice_labels[index])
candidate = candidates[chosen_index]
review_tab, explorer_tab = st.tabs(["Signal review", "Space & system builder"])

with review_tab:
    st.markdown("### Light curve")
    st.plotly_chart(make_light_curve_figure(time_values, detrended_flux, candidates), width="stretch")
    left, right = st.columns([1.5, 1])
    with left:
        folded_tab, zoom_tab = st.tabs(["Phase folded", "Transit zoom"])
        with folded_tab:
            st.plotly_chart(make_fold_figure(time_values, detrended_flux, candidate), width="stretch")
        with zoom_tab:
            st.plotly_chart(make_fold_figure(time_values, detrended_flux, candidate, zoom=True), width="stretch")
        st.markdown("#### Period search")
        st.plotly_chart(make_periodogram_figure(period_grid, period_power, candidate["period_days"]), width="stretch")
    with right:
        st.markdown("### Signal notes")
        st.write(candidate["explanation"])
        st.metric("Review status", candidate["status"])
        st.write(f"Estimated repeats across the data span: **{candidate['observed_events_estimate']:.1f}**")
        st.write(f"Transit epoch: **BKJD {candidate['epoch_bkjd']:.4f}**")
        st.markdown("### Archive context")
        try:
            labels, fetched_at = cached_target_labels(int(target_kic))
            if len(labels):
                view_cols = ["kepoi_name", "kepler_name", "koi_disposition", "koi_period", "koi_depth"]
                display = labels[view_cols].copy()
                display.columns = ["KOI", "Planet name", "Disposition", "Period (d)", "Depth (ppm)"]
                st.dataframe(display, hide_index=True, width="stretch")
                st.download_button(
                    "Download target KOI labels", labels.to_csv(index=False),
                    file_name=f"kic_{target_kic}_koi_labels.csv", mime="text/csv",
                )
            else:
                st.info("No classified KOI entries were found for this target.")
            st.caption(f"Labels retrieved {fetched_at} UTC; archive dispositions can change.")
        except DataUnavailableError as exc:
            st.warning(f"Catalog labels unavailable. {exc}")

with explorer_tab:
    st.markdown("### Navigate to the host star")
    st.caption("Host-star distance and sky position come from the Kepler Stellar catalog, not from the transit periodogram.")
    distance_pc = _number(star_properties, "dist")
    ra_degrees = _number(star_properties, "ra")
    dec_degrees = _number(star_properties, "dec")
    if distance_pc is not None and ra_degrees is not None and dec_degrees is not None:
        distance_ly = distance_pc * 3.26156
        position = star_position_lightyears(distance_pc, ra_degrees, dec_degrees)
        distance_plus = _number(star_properties, "dist_err1")
        distance_minus = _number(star_properties, "dist_err2")
        st.metric("Catalog distance", f"{distance_ly:,.1f} light-years")
        if distance_plus is not None or distance_minus is not None:
            plus_ly = abs(distance_plus or 0.0) * 3.26156
            minus_ly = abs(distance_minus or 0.0) * 3.26156
            st.caption(f"Reported distance uncertainty: +{plus_ly:.1f} / −{minus_ly:.1f} light-years.")
        progress = st.slider("Travel from Earth toward this host", 0, 100, 0, format="%d%%") / 100.0
        st.plotly_chart(make_galaxy_figure(position, progress), width="stretch", config={"scrollZoom": True, "displaylogo": False})
        st.caption("The map uses catalog right ascension, declination, and distance in an Earth-centered equatorial coordinate view. Drag to rotate; scroll to zoom.")
    else:
        st.info("A usable catalog distance and sky position were not found for this target. The local system builder can still be used.")
    if properties_fetched_at:
        st.caption(f"Kepler Stellar catalog lookup retrieved {properties_fetched_at} UTC.")

    st.markdown("---")
    render_system_builder(target_kic, candidate, chosen_index, star_properties)

