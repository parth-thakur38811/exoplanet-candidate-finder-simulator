# Exoplanet Candidate Finder

An interactive research MVP for inspecting **Kepler** stellar brightness measurements, searching for periodic transit-like dips, and ranking signals for human review. It is a triage tool: it does not confirm planets or make discoveries.

## What is included

- Streamlit UI with demo KIC targets and KIC identifier lookup.
- Lightkurve retrieval of public Kepler PDCSAP light curves from MAST, limited to one target at a time and cached locally.
- Flux cleanup, normalization, and long-window detrending intended to preserve short transits.
- Astropy Box Least Squares (BLS) period search and a ranked candidate table.
- Interactive Plotly light curve, phase-folded signal, and periodogram charts.
- Current per-target KOI label lookup from the NASA Exoplanet Archive, with retrieval time and a CSV download.
- Clean academic-style layout with separate signal-review and space/system-builder views.
- High-contrast light interface: black text on white form fields and surfaces, plus white labels on black space views.
- Earth-to-host navigation using Kepler Stellar catalog distance and sky position when available.
- Editable planetary hypotheses with a navigable 3D scene using the downloaded Sun, Mars, Neptune, Apocalyptic Planet, and starfield assets. Planets orbit and spin in accelerated time; orbital periods accept days or years, and each orbit has editable inclination, eccentricity, ascending node, periapsis, and starting mean anomaly, alongside axial tilt and spin period.
- Elliptic two-body Keplerian propagation solves Kepler's equation each frame, so orbital speed increases near periapsis. The host-plus-planet mass and entered period set the semi-major axis. A mass-weighted host-star reflex motion keeps the system's visual center of mass near the origin. The viewer offers presentation spacing, linear AU-proportional orbits with enlarged bodies, or linear AU-proportional distances and physical radii, plus pause, reset, and playback-speed controls; cyan axis markers show each planet's axial tilt.
- A normalized Newtonian gravity-well mesh shows the user-selected start-time snapshot with the same eccentric and inclined planet positions as the orbital model.
- The system builder uses an isolated Streamlit fragment, so changing an orbital value refreshes the simulator area without washing out the rest of the page.
- Blender scenes are exported as local GLB assets under `static/models/`; the starfield preview is local too. Three.js, OrbitControls, GLTFLoader, and their helpers are bundled under `static/vendor/`, so the simulator does not wait on a CDN or remote Draco decoder. Blender is needed only to replace or regenerate these assets. Source credits and licenses are in `static/models/ASSET_CREDITS.md` and `static/vendor/three/THREE_LICENSE.txt`.
- Optional PyTorch 1D CNN scoring mode. Without `models/vetting_cnn.pt`, the app explicitly uses a baseline BLS ranking.
- An opt-in training command that retrieves a bounded set of host stars, creates phase-folded labeled examples, and uses a host-level train/validation split.

## Interface previews

These screenshots show the Kepler analysis workflow and hypothetical-system builder. Transit rankings are prompts for follow-up review, not confirmed planet discoveries.

### Target overview

![Exoplanet Candidate Finder target overview with the selected Kepler star and data summary](docs/images/candidate-finder-overview.png)

### Ranked transit-like signals

![Ranked transit-like signals with period, depth, duration, signal-to-noise, and review status](docs/images/ranked-transit-signals.png)

### Hypothesis inputs

![Editable host-star and hypothetical planet inputs, including planet appearance selection](docs/images/hypothetical-system-inputs.png)

### Navigable orbital view

![Interactive 3D hypothetical planetary system with a glowing host star and orbiting planets](docs/images/orbital-view.png)

### Gravity-well illustration

![Gravity-well mesh for the hypothetical system, with the entered planetary values summarized below](docs/images/gravity-well-mesh.png)

## Run the app

Python 3.10 or newer is recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Choose a demo star or enter a KIC number in the sidebar. The first request needs an internet connection to MAST and the NASA Exoplanet Archive. Lightkurve downloads and Streamlit's cache are stored locally under `data/cache` (ignored by git).

The app only retrieves data for the selected target. The “Maximum Kepler quarters” setting limits how many light-curve products are requested. Start with the default 17 quarters for a longer baseline, or lower it to reduce the download.

## Train the optional CNN

Training is optional and can take time because it retrieves Kepler products for individual host stars. It fetches current labels, saves the label snapshot under `data/labels/`, and writes weights to `models/vetting_cnn.pt` (both locations are ignored by git).

```powershell
python -m exoplanet_finder.train_model --max-hosts 40 --epochs 12
```

Adjust `--max-hosts`, `--epochs`, and `--output` for your machine. The script uses confirmed planets and candidates as positive examples and false positives as negative examples; records without those dispositions are excluded. It splits by host star using a grouped split so a host does not appear in both training and validation sets. Very small or one-class samples are not enough to establish model quality.

When weights are available, the UI calls the output a **CNN resemblance score**. The score is not calibrated as the probability that a planet exists. The baseline score is a relative ranking based on BLS power and estimated repeat coverage; its status buckets are only review priorities.

## Data and interpretation

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) KOI cumulative table for candidate, confirmed, and false-positive dispositions.
- [Kepler public data at MAST](https://archive.stsci.edu/missions-and-data/kepler) for target light curves. Lightkurve applies its default quality-bit mask while downloading.
- [KOI disposition fields](https://exoplanet.ipac.caltech.edu/docs/API_kepcandidate_columns.html) for the meaning and changing nature of archive classifications.
- [Kepler Stellar catalog columns](https://exoplanetarchive.ipac.caltech.edu/docs/API_keplerstellar_columns.html) for the host-star distance, sky position, mass, and radius fields used by the explorer.
- [MAST Lightkurve tutorial](https://spacetelescope.github.io/mast_notebooks/notebooks/Kepler/lightcurve_analyzing_lc_products/lightcurve_analyzing_lc_products.html) for inspecting archive light curves.
- [NASA's Kepler laws overview](https://science.nasa.gov/solar-system/orbits-and-keplers-laws/) for the period–semi-major-axis relation used by the system builder.
- [KOI orbital inclination fields](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html) and [NASA planetary fact-sheet notes](https://nssdc.gsfc.nasa.gov/planetary/factsheet/fact_notes.html) for the sky-plane inclination and axial-tilt conventions.

Archive labels are a snapshot and can change. The app displays the time at which it retrieved a target's labels, and the download button saves that target's returned rows. The training command saves the complete labeled catalog used for a run.

## Current limits

- Kepler is the only mission wired into this MVP. TESS needs separate cadence/detrending settings and validation before model transfer.
- The default preprocessing removes invalid values and isolated outliers, normalizes each quarter, then flattens with a long window. Stellar variability, gaps, and broad events can still affect the result.
- BLS finds periodic box-like dips. It can also rank eclipsing binaries, artifacts, stellar variability, or period aliases.
- The CNN is a starter model trained from catalog-labeled examples, not a vetted astrophysics classifier. Its useful performance must be measured on a separate host-star test set before research use.
- Edits to star/planet mass, radius, orbital elements, and spin settings feed into the scene. The host star always uses the imported Sun model. The signal hypothesis has a fixed default appearance; researcher-added planets can select among local Blender appearance models. Those choices are visual only and do not infer a planet type. Unknown eccentricities, inclinations, axial tilts, and rotation periods begin as explicit editable assumptions. The candidate hypothesis starts at a transit-like phase for the circular, edge-on starting assumption; mean anomaly is editable. The 3D scene superposes independent two-body Keplerian solutions and estimates the star's reflex position from the instantaneous planet positions; it does not model planet-to-planet perturbations, resonances, tidal evolution, precession, or long-term stability. Log-scaled positions are for visibility; select linear AU-proportional spacing for orbital distances. Body sizes are exaggerated except in Full physical scale; its glow remains enlarged as a visibility marker. The gravity mesh is a normalized Newtonian-potential illustration, not a relativistic spacetime model.
- Planet input fields apply when committed with Enter or by leaving the field. Added rows start with complete editable values, and the BLS results are cached for the selected light curve and period range, so editing the hypothetical system does not repeat the transit search. The orbital view updates inside its own fragment, and the gravity mesh is stacked below it.
- The animation clock advances at a user-selected accelerated rate while preserving each body's entered revolution and rotation periods. The gravity-well mesh is a snapshot at the selected starting time and does not follow the browser animation clock.
- Transit-search periods, scores, and UI status labels are prompts for inspection. Only follow-up analysis and expert review can establish a planet.
