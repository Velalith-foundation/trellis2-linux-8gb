#!/usr/bin/env python3
"""Render a GLB from four angles into one PNG, off-screen on the GPU (pyrender, MIT; no nvdiffrast).

    $TRELLIS_HOME/venv/bin/python bench/render_views.py model.glb views.png [--size 512]
"""
import argparse, os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import numpy as np
np.infty = np.inf  # pyrender 0.1.45 still uses the alias NumPy 2 removed
import trimesh
import pyrender
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("glb"); ap.add_argument("out"); ap.add_argument("--size", type=int, default=512)
ap.add_argument("--label", default=None)
a = ap.parse_args()

tm = trimesh.load(a.glb, force="scene")
center = tm.bounds.mean(axis=0)
radius = float(np.linalg.norm(tm.bounds[1] - tm.bounds[0])) / 2
faces = sum(len(g.faces) for g in tm.geometry.values())

scene = pyrender.Scene(bg_color=[0.35, 0.35, 0.38, 1.0], ambient_light=[0.35, 0.35, 0.35])
for g in tm.geometry.values():
    scene.add(pyrender.Mesh.from_trimesh(g, smooth=False))
renderer = pyrender.OffscreenRenderer(a.size, a.size)
cam = pyrender.PerspectiveCamera(yfov=np.radians(35))


def look_at(eye, target, up=(0, 1, 0)):
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, eye
    return m


tiles = []
dist = radius / np.tan(np.radians(35) / 2) * 1.1
for name, yaw, pitch in [("front", 0, 15), ("3/4", 45, 20), ("side", 90, 10), ("back", 180, 15)]:
    y, p = np.radians(yaw), np.radians(pitch)
    eye = center + dist * np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
    pose = look_at(eye, center)
    cn = scene.add(cam, pose=pose)
    ln = scene.add(pyrender.DirectionalLight(intensity=3.0), pose=pose)
    color, _ = renderer.render(scene)
    scene.remove_node(cn); scene.remove_node(ln)
    im = Image.fromarray(color); ImageDraw.Draw(im).text((8, 8), name, fill=(255, 255, 255))
    tiles.append(im)

sheet = Image.new("RGB", (a.size * 4, a.size + 24), (30, 30, 30))
for i, t in enumerate(tiles):
    sheet.paste(t, (i * a.size, 24))
ImageDraw.Draw(sheet).text((8, 6), f"{a.label or os.path.basename(a.glb)}  |  {faces:,} triangles", fill=(255, 255, 255))
sheet.save(a.out)
print("wrote", a.out)
