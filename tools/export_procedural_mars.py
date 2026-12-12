"""Export the downloaded Procedural Mars Blender scene as a web-ready GLB.

Example:
  blender --background "Procedural Mars.blend" --python tools/export_procedural_mars.py -- \
      --output static/models/procedural_mars.glb
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import bpy


def arguments():
    extra = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--output",
        default=str(project_root / "static" / "models" / "procedural_mars.glb"),
        help="Destination GLB path.",
    )
    parser.add_argument(
        "--decimation",
        type=float,
        default=0.14,
        help="Keep this fraction of each mesh's triangles for a smaller web asset.",
    )
    return parser.parse_args(extra)


args = arguments()
output = Path(args.output).resolve()
output.parent.mkdir(parents=True, exist_ok=True)

for obj in list(bpy.context.scene.objects):
    if obj.type != "MESH":
        continue
    old_name = obj.name.lower()
    largest_dimension = max(float(value) for value in obj.dimensions)
    obj.name = "Mars Atmosphere" if "atmosphere" in old_name or largest_dimension > 1.8 else "Mars Surface"
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    for modifier in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    decimate = obj.modifiers.new("Web viewer detail reduction", "DECIMATE")
    decimate.ratio = min(1.0, max(0.02, float(args.decimation)))
    bpy.ops.object.modifier_apply(modifier=decimate.name)

bpy.ops.object.select_all(action="DESELECT")
mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
for obj in mesh_objects:
    obj.select_set(True)
if mesh_objects:
    bpy.context.view_layer.objects.active = mesh_objects[0]

bpy.ops.export_scene.gltf(
    filepath=str(output),
    export_format="GLB",
    export_animations=False,
    export_apply=True,
    use_selection=True,
    # Keep the browser viewer free of a remote Draco decoder dependency.
    export_draco_mesh_compression_enable=False,
)
print(f"Exported Blender planet mesh to {output}")
