"""Prepare metric scan meshes, textures and compact PhysX hulls from the YCB food set."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull


# Published YCB object masses in grams (Calli et al., Table II).
ITEMS = {"002_master_chef_can": 414, "003_cracker_box": 411, "004_sugar_box": 514,
         "005_tomato_soup_can": 349, "006_mustard_bottle": 603, "007_tuna_fish_can": 171,
         "008_pudding_box": 187, "009_gelatin_box": 97, "010_potted_meat_can": 370,
         "011_banana": 66, "012_strawberry": 18, "013_apple": 68, "014_lemon": 29,
         "015_peach": 33, "016_pear": 49, "017_orange": 47, "018_plum": 25}
SOURCE = "https://ycb-benchmarks.s3.amazonaws.com/data/google/"


def proxy(points):
    # Extreme scan vertices in uniformly distributed directions retain the
    # footprint and tips while keeping contact generation cheap.
    i = np.arange(96) + .5
    z = 1 - 2*i/len(i)
    theta = i * np.pi * (3 - np.sqrt(5))
    radial = np.sqrt(1-z*z)
    directions = np.vstack((np.eye(3), -np.eye(3), np.column_stack((radial*np.cos(theta), radial*np.sin(theta), z))))
    points = points[np.unique((points @ directions.T).argmax(axis=0))]
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    normals = np.cross(points[faces[:, 1]]-points[faces[:, 0]], points[faces[:, 2]]-points[faces[:, 0]])
    reverse = (normals * hull.equations[:, :3]).sum(1) < 0
    faces[reverse] = faces[reverse, ::-1]
    dims = np.ptp(points, axis=0)
    return {"shape": "hull", "points": points.round(6).tolist(), "faces": faces.tolist(),
            "widths": dims.tolist(), "height": float(dims[2]), "radius": float(min(dims[:2])/2),
            "footprint_radius": float(np.linalg.norm(points[:, :2], axis=1).max())}


def prepare(item, root):
    name = item + "_google_16k.tgz"
    archive = root / "raw" / name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        part = archive.with_suffix(".part")
        with urlopen(SOURCE + name, timeout=60) as response, part.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        part.replace(archive)
    out = root / item
    out.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        prefix = item + "/google_16k/"
        obj = tar.extractfile(prefix+"textured.obj").read().decode().splitlines()
        image = Image.open(io.BytesIO(tar.extractfile(prefix+"texture_map.png").read())).convert("RGB")
        image.thumbnail((768, 768))
        image.save(out / "texture.jpg", quality=90)
    points = np.array([s.split()[1:4] for s in obj if s.startswith("v ")], dtype=float)
    uv = np.array([s.split()[1:3] for s in obj if s.startswith("vt ")], dtype=float)
    faces = [[v.split("/") for v in s.split()[1:]] for s in obj if s.startswith("f ")]
    # Rotate only about Z. Keep the scan's support face and metric dimensions.
    _, axes = np.linalg.eigh(np.cov(points[:, :2].T))
    major = axes[:, -1]
    points[:, :2] = points[:, :2] @ np.array([[major[0], -major[1]], [major[1], major[0]]])
    points -= (points.max(0)+points.min(0))/2
    def tuples(a):
        return ", ".join("(" + ", ".join(f"{n:.6f}" for n in row) + ")" for row in a)
    def indices(k):
        return ", ".join(str(int(v[k])-1) for face in faces for v in face)
    text = '''#usda 1.0
(
    defaultPrim = "Product"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Product" {
    def Mesh "scan" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        rel material:binding = </Product/material>
''' + f"""        point3f[] points = [{tuples(points)}]
        int[] faceVertexCounts = [{', '.join(str(len(f)) for f in faces)}]
        int[] faceVertexIndices = [{indices(0)}]
        texCoord2f[] primvars:st = [{tuples(uv)}] (interpolation = "faceVarying")
        int[] primvars:st:indices = [{indices(1)}]
""" + '''    }
    def Material "material" {
        token outputs:surface.connect = </Product/material/surface.outputs:surface>
        def Shader "surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Product/material/texture.outputs:rgb>
            float inputs:roughness = 0.65
            token outputs:surface
        }
        def Shader "texture" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @texture.jpg@
            float2 inputs:st.connect = </Product/material/uv.outputs:result>
            float3 outputs:rgb
        }
        def Shader "uv" {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }
    }
}
'''
    (out / "scan.usda").write_text(text)
    return {"collision": proxy(points), "mass_kg": ITEMS[item]/1000,
            "appearance_usd": str(out / "scan.usda"), "source": SOURCE+name,
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/ycb_grocery"))
    root = parser.parse_args().root
    assets = {item[4:]: prepare(item, root) for item in ITEMS}
    for name, dims in (("barrier", [.08, .16, .15]), ("post", [.055, .055, .22])):
        corners = np.array([[x,y,z] for x in [-.5,.5] for y in [-.5,.5] for z in [-.5,.5]]) * dims
        assets[name] = {"mass_kg": 5., "obstacle": True, "collision": proxy(corners)}
    (root / "objects.json").write_text(json.dumps(assets, separators=(",", ":")) + "\n")
