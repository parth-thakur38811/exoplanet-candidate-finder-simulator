"""Self-hosted Three.js orbital viewer using local Blender GLB assets."""

from __future__ import annotations

import json
import math

from .system import EARTH_RADIUS_AU, SOLAR_RADIUS_AU, semimajor_axis_au


def orbital_viewer_html(
    planets, stellar_mass, stellar_radius, simulation_days, scale_mode="log", physical_sizes=False
) -> str:
    """Build an interactive HTML view of a hypothetical system."""
    payload = []
    for row in planets:
        period = float(row["period_days"])
        mass = float(row.get("mass_earth") or 0.0)
        radius = float(row.get("radius_earth") or 0.0)
        model = str(row.get("model") or "Neptune")
        eccentricity = float(min(max(float(row.get("eccentricity", 0.0)), 0.0), 0.95))
        axis_au = semimajor_axis_au(period, stellar_mass, mass)
        display_radius_earth = max(radius * EARTH_RADIUS_AU, 1e-7) if physical_sizes else 0.025 + 0.035 * math.log1p(max(radius, 0.0))
        payload.append({
            "name": str(row.get("name") or "Hypothetical planet"),
            "period": period,
            "mass": mass,
            "radius": radius,
            "model": model,
            "axisAu": axis_au,
            "maxOrbitAu": axis_au * (1.0 + eccentricity),
            "visualRadius": display_radius_earth,
            "eccentricity": eccentricity,
            "inclinationDeg": float(row.get("inclination_deg", 90.0)),
            "ascendingNodeDeg": float(row.get("ascending_node_deg", 0.0)),
            "periapsisDeg": float(row.get("periapsis_deg", 0.0)),
            "meanAnomalyDeg": float(row.get("mean_anomaly_deg", 0.0)),
            "axialTiltDeg": float(row.get("axial_tilt_deg", 0.0)),
            "rotationPeriodHours": max(float(row.get("rotation_period_hours", 24.0)), 0.01),
        })
    safe_payload = json.dumps(payload, ensure_ascii=True).replace("</", "<\\/")
    safe_simulation = json.dumps({
        "startDays": float(simulation_days),
        "scaleMode": "linear" if scale_mode == "linear" else "log",
        "physicalSizes": bool(physical_sizes),
        "scaleLabel": "linear AU · true radii" if physical_sizes else (
            "linear AU · enlarged models" if scale_mode == "linear" else "log orbits · enlarged models"
        ),
    })
    safe_star = json.dumps({
        "mass": float(stellar_mass),
        "radius": float(stellar_radius),
        "visualRadius": max(float(stellar_radius) * SOLAR_RADIUS_AU, 1e-6) if physical_sizes else (
            0.13 + 0.035 * math.log1p(max(float(stellar_radius), 0.0))
        ),
    })

    return r"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <script type="importmap">
    {"imports":{"three":"/app/static/vendor/three/three.module.js"}}
  </script>
  <style>
    html, body { margin:0; width:100%; height:100%; overflow:hidden; background:#000; color:#fff; font-family:Arial,sans-serif; }
    #stage { position:relative; width:100%; height:570px; background:#000; }
    canvas { display:block; width:100%; height:100%; }
    .panel { position:absolute; z-index:2; top:12px; left:12px; padding:8px 10px; border:1px solid rgba(255,255,255,.76); border-radius:4px; background:rgba(0,0,0,.8); color:#fff; font-size:12px; line-height:1.5; pointer-events:none; }
    #help { left:auto; right:12px; text-align:right; }
    #status { position:absolute; z-index:2; left:12px; bottom:12px; max-width:80%; padding:6px 8px; border-radius:3px; background:rgba(0,0,0,.84); color:#fff; font-size:12px; }
    #tip { position:absolute; z-index:3; display:none; padding:7px 9px; border:1px solid #fff; border-radius:3px; background:#000; color:#fff; font-size:12px; pointer-events:none; white-space:pre-line; }
    #hud { position:absolute; z-index:3; right:12px; bottom:12px; display:flex; gap:8px; align-items:center; padding:7px 9px; border:1px solid rgba(255,255,255,.65); border-radius:4px; background:rgba(0,0,0,.88); color:#fff; font-size:12px; }
    #hud button, #hud select { color:#fff; background:#10141b; border:1px solid #77808e; border-radius:3px; padding:5px 7px; }
    #hud button { cursor:pointer; }
    #elapsed { min-width:132px; font-variant-numeric:tabular-nums; }
    @media (max-width:720px) { #help { display:none; } #hud { left:8px; right:8px; gap:5px; justify-content:space-between; bottom:42px; padding:6px; } #hud button, #hud select { padding:4px 5px; font-size:11px; } #elapsed { min-width:0; font-size:11px; } #status { max-width:calc(100% - 24px); } }
  </style>
</head>
<body>
  <div id="stage">
    <div class="panel" id="legend">Keplerian model</div>
    <div class="panel" id="help">Observer +Z · drag to orbit · cyan line = spin axis</div>
    <div id="status">Starting local 3D viewer…</div>
    <div id="hud"><span id="elapsed">T + 0.00 d</span><button id="play">Pause</button><button id="reset">Reset</button><label for="speed">Speed</label><select id="speed"><option value="1">1 d/s</option><option value="10" selected>10 d/s</option><option value="100">100 d/s</option><option value="1000">1,000 d/s</option><option value="10000">10,000 d/s</option></select></div>
    <div id="tip"></div>
  </div>
  <script type="module">
    import * as THREE from "three";
    import { OrbitControls } from "/app/static/vendor/three/OrbitControls.js";
    import { GLTFLoader } from "/app/static/vendor/three/GLTFLoader.js";

    const SYSTEM = __SYSTEM_JSON__;
    const STAR = __STAR_JSON__;
    const SIMULATION = __SIMULATION_JSON__;
    const ROOT = "/app/static/models/";
    const MODEL_URLS = {
      "Mars": ROOT + "procedural_mars.glb",
      "Neptune": ROOT + "neptune.glb",
      "Lava world": ROOT + "apocalyptic_planet.glb",
    };
    const stage = document.getElementById("stage");
    const status = document.getElementById("status");
    const tip = document.getElementById("tip");
    document.getElementById("legend").textContent = `Keplerian model · ${SIMULATION.scaleLabel}`;
    const elapsedLabel = document.getElementById("elapsed");
    const playButton = document.getElementById("play");
    const resetButton = document.getElementById("reset");
    const speedSelect = document.getElementById("speed");

    function displayDistance(au) {
      return SIMULATION.scaleMode === "linear" ? au : Math.log1p(Math.max(au, 0) / 0.05);
    }
    function solveEccentricAnomaly(meanAnomaly, eccentricity) {
      let anomaly = eccentricity < 0.8 ? meanAnomaly : Math.PI;
      for (let i = 0; i < 12; i++) {
        const residual = anomaly - eccentricity * Math.sin(anomaly) - meanAnomaly;
        const step = residual / (1 - eccentricity * Math.cos(anomaly));
        anomaly -= step;
        if (Math.abs(step) < 1e-12) break;
      }
      return anomaly;
    }
    function orbitalPointAu(data, eccentricAnomaly) {
      const e = data.eccentricity;
      const xOrbit = data.axisAu * (Math.cos(eccentricAnomaly) - e);
      const yOrbit = data.axisAu * Math.sqrt(1 - e * e) * Math.sin(eccentricAnomaly);
      const x = xOrbit;
      const y = yOrbit;
      const inc = THREE.MathUtils.degToRad(data.inclinationDeg);
      const node = THREE.MathUtils.degToRad(data.ascendingNodeDeg);
      const peri = THREE.MathUtils.degToRad(data.periapsisDeg);
      const ci = Math.cos(inc), si = Math.sin(inc);
      const cn = Math.cos(node), sn = Math.sin(node);
      const cw = Math.cos(peri), sw = Math.sin(peri);
      return new THREE.Vector3(
        (cn * cw - sn * sw * ci) * x + (-cn * sw - sn * cw * ci) * y,
        (sn * cw + cn * sw * ci) * x + (-sn * sw + cn * cw * ci) * y,
        sw * si * x + cw * si * y
      );
    }
    function toScenePoint(pointAu) {
      const radiusAu = pointAu.length();
      return radiusAu > 0 ? pointAu.clone().multiplyScalar(displayDistance(radiusAu) / radiusAu) : pointAu.clone();
    }
    function orbitalPoint(data, eccentricAnomaly) {
      return toScenePoint(orbitalPointAu(data, eccentricAnomaly));
    }

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);
    const farthestOrbit = Math.max(1.5, ...SYSTEM.map(p => displayDistance(p.maxOrbitAu)));
    const sceneExtent = Math.max(2.4, farthestOrbit * 1.35);
    const cameraNear = SIMULATION.physicalSizes ? 1e-7 : 0.01;
    const camera = new THREE.PerspectiveCamera(52, stage.clientWidth / stage.clientHeight, cameraNear, Math.max(1000, sceneExtent * 30));
    // +Z is the line of sight, so the displayed inclination follows the usual
    // exoplanet convention: 0° face-on and 90° edge-on.
    camera.position.set(0, 0, sceneExtent * 2.4);

    const renderer = new THREE.WebGLRenderer({ antialias:true, alpha:false });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(stage.clientWidth, stage.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.25;
    stage.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = SIMULATION.physicalSizes ? Math.max(cameraNear * 10, Math.min(STAR.visualRadius * 0.02, 1e-4)) : 0.35;
    controls.maxDistance = sceneExtent * 7;
    controls.target.set(0, 0, 0);

    scene.add(new THREE.AmbientLight(0xffffff, 1.1));
    const keyLight = new THREE.PointLight(0xffa33c, 35, sceneExtent * 8, 1.5);
    keyLight.position.set(0, 0, 0);
    scene.add(keyLight);
    const hostGroup = new THREE.Group();
    const orbitSystem = new THREE.Group();
    scene.add(hostGroup, orbitSystem);

    function seededRandom(seed) {
      let x = seed >>> 0;
      return () => { x = (1664525 * x + 1013904223) >>> 0; return x / 4294967296; };
    }
    const random = seededRandom(71);
    const starPositions = new Float32Array(1400 * 3);
    for (let i = 0; i < 1400; i++) {
      const r = sceneExtent * (2.0 + random() * 5.0);
      const a = random() * Math.PI * 2;
      const z = (random() * 2 - 1) * sceneExtent * 4;
      starPositions[i * 3] = Math.cos(a) * r;
      starPositions[i * 3 + 1] = Math.sin(a) * r;
      starPositions[i * 3 + 2] = z;
    }
    const starGeometry = new THREE.BufferGeometry();
    starGeometry.setAttribute("position", new THREE.BufferAttribute(starPositions, 3));
    const starField = new THREE.Points(starGeometry, new THREE.PointsMaterial({ color:0xffffff, size:1.25, sizeAttenuation:false }));
    scene.add(starField);

    const assetState = { background:false, backgroundFallback:false, sun:false, sunFallback:false, planets:0, planetSettled:0, planetFallbacks:0, total:SYSTEM.length };
    function updateStatus() {
      const finished = assetState.background && assetState.sun && assetState.planetSettled >= assetState.total;
      if (finished) {
        const sky = assetState.backgroundFallback ? "starfield preview unavailable" : "Blender starfield loaded";
        const sun = assetState.sunFallback ? "Sun preview shown" : "Blender Sun loaded";
        const planets = `${assetState.planets}/${assetState.total} Blender planet models loaded`;
        status.textContent = `Scene ready · ${sun} · ${planets} · ${sky}`;
      } else {
        status.textContent = `Loading local Blender scene… Sun ${assetState.sun ? "ready" : "loading"} · background ${assetState.background ? "ready" : "loading"} · planets ${assetState.planets}/${assetState.total}`;
      }
    }

    const backgroundUrl = ROOT + "procedural_starfield_preview.jpg";
    new THREE.TextureLoader().load(backgroundUrl, texture => {
      texture.colorSpace = THREE.SRGBColorSpace;
      const backdrop = new THREE.Mesh(
        new THREE.SphereGeometry(sceneExtent * 18, 48, 32),
        new THREE.MeshBasicMaterial({ map:texture, side:THREE.BackSide, depthWrite:false, depthTest:false })
      );
      backdrop.renderOrder = -10;
      scene.add(backdrop);
      assetState.background = true;
      updateStatus();
    }, undefined, error => {
      console.warn("Could not load the local Blender starfield preview", error);
      assetState.background = true;
      assetState.backgroundFallback = true;
      updateStatus();
    });

    function glowTexture(colorA, colorB) {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 128;
      const ctx = canvas.getContext("2d");
      const gradient = ctx.createRadialGradient(64, 64, 2, 64, 64, 63);
      gradient.addColorStop(0, colorA);
      gradient.addColorStop(0.28, colorB);
      gradient.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, 128, 128);
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      return texture;
    }

    function labelSprite(text, scale=0.24) {
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");
      ctx.font = "bold 30px Arial";
      const width = Math.ceil(ctx.measureText(text).width + 28);
      canvas.width = Math.max(width, 80);
      canvas.height = 54;
      const c = canvas.getContext("2d");
      c.font = "bold 30px Arial";
      c.fillStyle = "#ffffff";
      c.textAlign = "center";
      c.fillText(text, canvas.width / 2, 38);
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map:texture, transparent:true, depthWrite:false }));
      sprite.scale.set(scale * canvas.width / canvas.height, scale, 1);
      return sprite;
    }

    const starRadius = STAR.visualRadius;
    const starCore = new THREE.Mesh(
      new THREE.SphereGeometry(starRadius, 48, 32),
      new THREE.MeshStandardMaterial({ color:0xffb52f, emissive:0xff6a00, emissiveIntensity:2.2, roughness:0.25 })
    );
    hostGroup.add(starCore);
    const starGlow = new THREE.Sprite(new THREE.SpriteMaterial({
      map:glowTexture("rgba(255,250,210,.95)", "rgba(255,125,18,.5)"),
      color:0xffa12e, transparent:true, blending:THREE.AdditiveBlending, depthWrite:false,
    }));
    starGlow.scale.set(starRadius * 8.4, starRadius * 8.4, 1);
    hostGroup.add(starGlow);
    const starLabel = labelSprite("Host star", 0.20);
    starLabel.position.set(0, 0, starRadius * 2.3);
    hostGroup.add(starLabel);

    const loader = new GLTFLoader();
    const modelPromises = new Map();
    function loadModel(url) {
      if (!modelPromises.has(url)) {
        modelPromises.set(url, new Promise((resolve, reject) => {
          loader.load(url, gltf => resolve(gltf.scene), undefined, reject);
        }));
      }
      return modelPromises.get(url);
    }
    function centeredModel(source, diameter) {
      const imported = source.clone(true);
      const bounds = new THREE.Box3().setFromObject(imported);
      const size = bounds.getSize(new THREE.Vector3());
      const center = bounds.getCenter(new THREE.Vector3());
      const modelDiameter = Math.max(size.x, size.y, size.z, 1e-6);
      imported.position.sub(center);
      imported.scale.setScalar(diameter / modelDiameter);
      return imported;
    }

    const planetGlowTexture = glowTexture("rgba(185,250,255,.9)", "rgba(0,115,255,.55)");
    const planetEntries = [];
    const hitMeshes = [];
    const meshEntries = new Map();
    for (const data of SYSTEM) {
      const orbitPoints = [];
      for (let i = 0; i <= 440; i++) {
        const eccentricAnomaly = 2 * Math.PI * i / 440;
        orbitPoints.push(orbitalPoint(data, eccentricAnomaly));
      }
      const orbit = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(orbitPoints),
        new THREE.LineBasicMaterial({ color:0x247cff, transparent:true, opacity:0.8 })
      );
      orbitSystem.add(orbit);

      const bodyGroup = new THREE.Group();
      orbitSystem.add(bodyGroup);
      const orbitalFrame = new THREE.Group();
      bodyGroup.add(orbitalFrame);
      const axialFrame = new THREE.Group();
      axialFrame.rotation.x = THREE.MathUtils.degToRad(data.axialTiltDeg);
      orbitalFrame.add(axialFrame);
      const spinGroup = new THREE.Group();
      axialFrame.add(spinGroup);
      const modelRoot = new THREE.Group();
      // Blender/glTF planet poles are local Y; align the pole to the orbital normal (+Z).
      modelRoot.rotation.x = Math.PI / 2;
      spinGroup.add(modelRoot);
      const visualRadius = data.visualRadius;
      const spinAxisLength = SIMULATION.physicalSizes ? Math.max(visualRadius * 2.3, sceneExtent * 0.03) : visualRadius * 2.3;
      const spinAxisMarker = new THREE.ArrowHelper(
        new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, 0),
        spinAxisLength, 0x75e8ff, spinAxisLength * 0.22, spinAxisLength * 0.11
      );
      axialFrame.add(spinAxisMarker);
      const glow = new THREE.Sprite(new THREE.SpriteMaterial({
        map:planetGlowTexture, color:0x168cff, transparent:true, opacity:0.9,
        blending:THREE.AdditiveBlending, depthWrite:false,
      }));
      const glowDiameter = 2 * visualRadius * (1.8 + 0.8 * Math.log1p(data.mass));
      const visibleGlowDiameter = SIMULATION.physicalSizes ? Math.max(glowDiameter, sceneExtent * 0.008) : glowDiameter;
      glow.scale.set(visibleGlowDiameter, visibleGlowDiameter, 1);
      bodyGroup.add(glow);

      const fallback = new THREE.Mesh(
        new THREE.SphereGeometry(visualRadius, 32, 24),
        new THREE.MeshStandardMaterial({ color:0x087cff, emissive:0x005eff, emissiveIntensity:1.5, roughness:0.35 })
      );
      modelRoot.add(fallback);
      const label = labelSprite(data.name, 0.17);
      label.position.set(0, visualRadius * 2.5, 0);
      bodyGroup.add(label);
      planetEntries.push({ data, bodyGroup, orbitalFrame, spinGroup, modelRoot, fallback, visualRadius });
      hitMeshes.push(fallback);
      meshEntries.set(fallback.id, planetEntries[planetEntries.length - 1]);
    }

    const orbitalNormal = new THREE.Vector3(0, 0, 1);
    function updatePlanetPositions(simulationDays) {
      const totalMassEarth = STAR.mass * 332946 + SYSTEM.reduce((sum, planet) => sum + planet.mass, 0);
      const starPositionAu = new THREE.Vector3(0, 0, 0);
      const relativePositions = new Map();
      for (const entry of planetEntries) {
        const { data } = entry;
        const meanAnomaly = (THREE.MathUtils.degToRad(data.meanAnomalyDeg) + 2 * Math.PI * (simulationDays / data.period)) % (2 * Math.PI);
        const eccentricAnomaly = solveEccentricAnomaly(meanAnomaly, data.eccentricity);
        const relativePosition = orbitalPointAu(data, eccentricAnomaly);
        relativePositions.set(entry, { relativePosition, eccentricAnomaly });
        starPositionAu.addScaledVector(relativePosition, -data.mass / totalMassEarth);
      }
      const starScenePosition = toScenePoint(starPositionAu);
      hostGroup.position.copy(starScenePosition);
      orbitSystem.position.copy(starScenePosition);
      keyLight.position.copy(starScenePosition);
      for (const entry of planetEntries) {
        const { data, bodyGroup, orbitalFrame, spinGroup } = entry;
        const { relativePosition, eccentricAnomaly } = relativePositions.get(entry);
        bodyGroup.position.copy(toScenePoint(relativePosition));
        const inc = THREE.MathUtils.degToRad(data.inclinationDeg);
        const node = THREE.MathUtils.degToRad(data.ascendingNodeDeg);
        const normal = new THREE.Vector3(Math.sin(node) * Math.sin(inc), -Math.cos(node) * Math.sin(inc), Math.cos(inc)).normalize();
        orbitalFrame.quaternion.setFromUnitVectors(orbitalNormal, normal);
        spinGroup.rotation.z = (2 * Math.PI * ((simulationDays * 24) / data.rotationPeriodHours)) % (2 * Math.PI);
      }
    }

    const sunUrl = ROOT + "sun.glb";
    loadModel(sunUrl).then(source => {
      const importedSun = centeredModel(source, starRadius * 2.0);
      hostGroup.add(importedSun);
      starCore.visible = false;
      assetState.sun = true;
      updateStatus();
    }).catch(error => {
      console.warn("Could not load the local Blender Sun model", error);
      assetState.sun = true;
      assetState.sunFallback = true;
      updateStatus();
    });

    for (const entry of planetEntries) {
      const modelName = entry.data.model in MODEL_URLS ? entry.data.model : "Neptune";
      const modelUrl = MODEL_URLS[modelName];
      loadModel(modelUrl).then(source => {
        entry.modelRoot.remove(entry.fallback);
        const fallbackIndex = hitMeshes.indexOf(entry.fallback);
        if (fallbackIndex >= 0) hitMeshes.splice(fallbackIndex, 1);
        meshEntries.delete(entry.fallback.id);
        const importedPlanet = centeredModel(source, 2 * entry.visualRadius);
        importedPlanet.traverse(object => {
          if (!object.isMesh) return;
          object.geometry.computeVertexNormals();
          if (modelName === "Lava world") {
            const part = object.name.toLowerCase();
            const isAtmosphere = part.includes("atmosphere");
            const isCloud = part.includes("cloud");
            object.material = new THREE.MeshStandardMaterial({
              color:isAtmosphere ? 0xff6b16 : (isCloud ? 0xff982d : 0xb92c0c),
              emissive:isAtmosphere ? 0xff4a0a : 0x7d1600,
              emissiveIntensity:isAtmosphere ? 0.4 : 0.8,
              transparent:isAtmosphere, opacity:isAtmosphere ? 0.22 : 1,
              roughness:0.62, side:isAtmosphere ? THREE.DoubleSide : THREE.FrontSide,
              depthWrite:!isAtmosphere,
            });
          }
          if (!object.name.toLowerCase().includes("atmosphere")) {
            hitMeshes.push(object);
            meshEntries.set(object.id, entry);
          }
        });
        entry.modelRoot.add(importedPlanet);
        assetState.planets += 1;
        assetState.planetSettled += 1;
        updateStatus();
      }).catch(error => {
        console.warn(`Could not load local ${modelName} model`, error);
        assetState.planetSettled += 1;
        assetState.planetFallbacks += 1;
        updateStatus();
      });
    }

    window.setTimeout(() => {
      if (assetState.planetSettled < assetState.total || !assetState.sun || !assetState.background) {
        status.textContent = "A Blender asset is taking longer to load. The interactive preview remains available.";
      }
    }, 8000);

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    renderer.domElement.addEventListener("pointermove", event => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const intersections = raycaster.intersectObjects(hitMeshes, true);
      if (!intersections.length) { tip.style.display = "none"; return; }
      const entry = meshEntries.get(intersections[0].object.id);
      if (!entry) { tip.style.display = "none"; return; }
      const d = entry.data;
      tip.textContent = `${d.name} · ${d.model}\nOrbit: ${(d.period / 365.25).toPrecision(4)} yr (${d.period.toPrecision(5)} d) · a=${d.axisAu.toPrecision(4)} AU · e=${d.eccentricity.toFixed(3)}\nInclination: ${d.inclinationDeg.toFixed(1)}° · M₀: ${d.meanAnomalyDeg.toFixed(1)}° · axial tilt: ${d.axialTiltDeg.toFixed(1)}°\nSpin: ${d.rotationPeriodHours.toPrecision(4)} h · mass: ${d.mass} M⊕ · radius: ${d.radius} R⊕`;
      tip.style.display = "block";
      const stageRect = stage.getBoundingClientRect();
      tip.style.left = `${Math.min(event.clientX - stageRect.left + 12, stageRect.width - 270)}px`;
      tip.style.top = `${Math.max(48, event.clientY - stageRect.top + 12)}px`;
    });
    renderer.domElement.addEventListener("pointerleave", () => { tip.style.display = "none"; });

    const resize = new ResizeObserver(() => {
      const width = stage.clientWidth;
      const height = stage.clientHeight;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
    });
    resize.observe(stage);
    let simulationDays = SIMULATION.startDays;
    let daysPerSecond = Number(speedSelect.value);
    let playing = true;
    let previousFrame = performance.now();
    function updateElapsedLabel() {
      elapsedLabel.textContent = `T + ${simulationDays.toFixed(2)} d · ${(simulationDays / 365.25).toFixed(3)} yr`;
    }
    playButton.addEventListener("click", () => {
      playing = !playing;
      playButton.textContent = playing ? "Pause" : "Play";
    });
    resetButton.addEventListener("click", () => {
      simulationDays = SIMULATION.startDays;
      updatePlanetPositions(simulationDays);
      updateElapsedLabel();
    });
    speedSelect.addEventListener("change", () => { daysPerSecond = Number(speedSelect.value); });
    function animate(now) {
      requestAnimationFrame(animate);
      const deltaSeconds = Math.min(Math.max((now - previousFrame) / 1000, 0), 0.1);
      previousFrame = now;
      if (playing) simulationDays += deltaSeconds * daysPerSecond;
      updatePlanetPositions(simulationDays);
      updateElapsedLabel();
      controls.update();
      renderer.render(scene, camera);
    }
    requestAnimationFrame(animate);
  </script>
</body>
</html>""".replace("__SYSTEM_JSON__", safe_payload).replace("__STAR_JSON__", safe_star).replace(
        "__SIMULATION_JSON__", safe_simulation
    )
