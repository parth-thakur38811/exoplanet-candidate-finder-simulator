"""Self-hosted Three.js orbital viewer using local Blender GLB assets."""

from __future__ import annotations

import json
import math

from .system import display_radius, semimajor_axis_au


def orbital_viewer_html(planets, stellar_mass, stellar_radius, simulation_days) -> str:
    """Build an interactive HTML view of a hypothetical system."""
    payload = []
    for row in planets:
        period = float(row["period_days"])
        mass = float(row.get("mass_earth") or 0.0)
        radius = float(row.get("radius_earth") or 0.0)
        model = str(row.get("model") or "Neptune")
        axis_au = semimajor_axis_au(period, stellar_mass, mass)
        payload.append({
            "name": str(row.get("name") or "Hypothetical planet"),
            "period": period,
            "mass": mass,
            "radius": radius,
            "model": model,
            "axisAu": axis_au,
            "orbitRadius": display_radius(axis_au),
            "visualRadius": 0.025 + 0.035 * math.log1p(max(radius, 0.0)),
            "phase": 2.0 * math.pi * float(simulation_days) / period,
        })
    safe_payload = json.dumps(payload, ensure_ascii=True).replace("</", "<\\/")
    safe_star = json.dumps({
        "mass": float(stellar_mass),
        "radius": float(stellar_radius),
        "visualRadius": 0.13 + 0.035 * math.log1p(max(float(stellar_radius), 0.0)),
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
  </style>
</head>
<body>
  <div id="stage">
    <div class="panel" id="legend">Hypothetical system · orbital spacing shown on a log scale</div>
    <div class="panel" id="help">Drag to orbit · scroll to zoom · right-drag to pan</div>
    <div id="status">Starting local 3D viewer…</div>
    <div id="tip"></div>
  </div>
  <script type="module">
    import * as THREE from "three";
    import { OrbitControls } from "/app/static/vendor/three/OrbitControls.js";
    import { GLTFLoader } from "/app/static/vendor/three/GLTFLoader.js";

    const SYSTEM = __SYSTEM_JSON__;
    const STAR = __STAR_JSON__;
    const ROOT = "/app/static/models/";
    const MODEL_URLS = {
      "Mars": ROOT + "procedural_mars.glb",
      "Neptune": ROOT + "neptune.glb",
      "Lava world": ROOT + "apocalyptic_planet.glb",
    };
    const stage = document.getElementById("stage");
    const status = document.getElementById("status");
    const tip = document.getElementById("tip");

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);
    const camera = new THREE.PerspectiveCamera(52, stage.clientWidth / stage.clientHeight, 0.01, 1000);
    const farthestOrbit = Math.max(1.5, ...SYSTEM.map(p => p.orbitRadius));
    const sceneExtent = Math.max(2.4, farthestOrbit * 1.35);
    camera.position.set(sceneExtent * 0.9, -sceneExtent * 1.7, sceneExtent * 1.1);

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
    controls.minDistance = 0.35;
    controls.maxDistance = sceneExtent * 7;
    controls.target.set(0, 0, 0);

    scene.add(new THREE.AmbientLight(0xffffff, 1.1));
    const keyLight = new THREE.PointLight(0xffa33c, 35, sceneExtent * 8, 1.5);
    keyLight.position.set(0, 0, 0);
    scene.add(keyLight);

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
    scene.add(starCore);
    const starGlow = new THREE.Sprite(new THREE.SpriteMaterial({
      map:glowTexture("rgba(255,250,210,.95)", "rgba(255,125,18,.5)"),
      color:0xffa12e, transparent:true, blending:THREE.AdditiveBlending, depthWrite:false,
    }));
    starGlow.scale.set(starRadius * 8.4, starRadius * 8.4, 1);
    scene.add(starGlow);
    const starLabel = labelSprite("Host star", 0.20);
    starLabel.position.set(0, 0, starRadius * 2.3);
    scene.add(starLabel);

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
      for (let i = 0; i <= 220; i++) {
        const angle = 2 * Math.PI * i / 220;
        orbitPoints.push(new THREE.Vector3(data.orbitRadius * Math.cos(angle), data.orbitRadius * Math.sin(angle), 0));
      }
      const orbit = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(orbitPoints),
        new THREE.LineBasicMaterial({ color:0x247cff, transparent:true, opacity:0.8 })
      );
      scene.add(orbit);

      const bodyGroup = new THREE.Group();
      scene.add(bodyGroup);
      const visualRadius = data.visualRadius;
      const glow = new THREE.Sprite(new THREE.SpriteMaterial({
        map:planetGlowTexture, color:0x168cff, transparent:true, opacity:0.9,
        blending:THREE.AdditiveBlending, depthWrite:false,
      }));
      const glowDiameter = 2 * visualRadius * (1.8 + 0.8 * Math.log1p(data.mass));
      glow.scale.set(glowDiameter, glowDiameter, 1);
      bodyGroup.add(glow);

      const fallback = new THREE.Mesh(
        new THREE.SphereGeometry(visualRadius, 32, 24),
        new THREE.MeshStandardMaterial({ color:0x087cff, emissive:0x005eff, emissiveIntensity:1.5, roughness:0.35 })
      );
      bodyGroup.add(fallback);
      const label = labelSprite(data.name, 0.17);
      label.position.set(0, visualRadius * 2.5, 0);
      bodyGroup.add(label);
      planetEntries.push({ data, bodyGroup, fallback, visualRadius });
      hitMeshes.push(fallback);
      meshEntries.set(fallback.id, planetEntries[planetEntries.length - 1]);
    }

    function updatePlanetPositions() {
      for (const entry of planetEntries) {
        const { data, bodyGroup } = entry;
        bodyGroup.position.set(data.orbitRadius * Math.cos(data.phase), data.orbitRadius * Math.sin(data.phase), 0);
      }
    }
    updatePlanetPositions();

    const sunUrl = ROOT + "sun.glb";
    loadModel(sunUrl).then(source => {
      const importedSun = centeredModel(source, starRadius * 2.0);
      scene.add(importedSun);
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
        entry.bodyGroup.remove(entry.fallback);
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
        entry.bodyGroup.add(importedPlanet);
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
      tip.textContent = `${d.name} · ${d.model}\nPeriod: ${d.period.toFixed(4)} days · a: ${d.axisAu.toPrecision(4)} AU\nMass: ${d.mass} M⊕ · Radius: ${d.radius} R⊕`;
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
    function animate() {
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }
    animate();
  </script>
</body>
</html>""".replace("__SYSTEM_JSON__", safe_payload).replace("__STAR_JSON__", safe_star)
