"""Export the downloaded Sun, Neptune, and Apocalyptic Planet Blender scenes.

Run from the project root, for example:
  blender --background "C:/Users/parth/Downloads/Sun.zip extracted/sun.blend" \
      --python tools/export_downloaded_models.py -- --asset sun --output static/models/sun.glb

The source Blender files stay in Downloads; this exports only web-ready meshes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import bpy


ASSET_OBJECTS = {
    "sun": {"Icosphere", "Icosphere.001"},
    "neptune": {"Uranus", "Clouds"},
    "apocalyptic": {"PLANET SPHERE", "CLOUD SPHERE", "ATMOSPHERE"},
}


def arguments():
    extra = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", choices=ASSET_OBJECTS, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--decimation", type=float, default=0.5)
    return parser.parse_args(extra)


args = arguments()
output = Path(args.output).resolve()
output.parent.mkdir(parents=True, exist_ok=True)
allowed = ASSET_OBJECTS[args.asset]
selected = [
    obj for obj in bpy.context.scene.objects
    if obj.type == "MESH" and obj.name in allowed
]
if not selected:
    raise RuntimeError(f"No expected mesh objects found for {args.asset}: {sorted(allowed)}")

if args.asset == "sun":
    for obj in selected:
        material = bpy.data.materials.new("Sun outer glow" if obj.name.endswith("001") else "Sun photosphere")
        material.diffuse_color = (1.0, 0.36, 0.025, 1.0) if obj.name.endswith("001") else (1.0, 0.62, 0.08, 1.0)
        material.use_nodes = True
        principled = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        principled.inputs["Base Color"].default_value = material.diffuse_color
        principled.inputs["Emission Color"].default_value = (1.0, 0.2, 0.015, 1.0)
        principled.inputs["Emission Strength"].default_value = 0.8 if obj.name.endswith("001") else 1.35
        principled.inputs["Roughness"].default_value = 0.32
        obj.data.materials.clear()
        obj.data.materials.append(material)

bpy.ops.object.select_all(action="DESELECT")
for obj in selected:
    obj.select_set(True)
bpy.context.view_layer.objects.active = selected[0]

for obj in selected:
    bpy.context.view_layer.objects.active = obj
    for modifier in list(obj.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        except RuntimeError:
            pass
    if obj.data.polygons and len(obj.data.polygons) > 12000 and args.decimation < 1.0:
        decimate = obj.modifiers.new("Web viewer detail reduction", "DECIMATE")
        decimate.ratio = min(1.0, max(0.05, float(args.decimation)))
        bpy.ops.object.modifier_apply(modifier=decimate.name)

bpy.ops.file.pack_all()
bpy.ops.export_scene.gltf(
    filepath=str(output),
    export_format="GLB",
    export_animations=False,
    export_apply=True,
    use_selection=True,
    export_cameras=False,
    export_lights=False,
    export_draco_mesh_compression_enable=False,
)
print(f"Exported {args.asset} Blender model to {output}")
