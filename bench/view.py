#!/usr/bin/env python3
"""Open a GLB in an interactive window. Left-drag: rotate, right-drag or scroll: zoom, middle-drag: pan,
L: toggle lighting, W: wireframe, Q or Esc: close.     python bench/view.py model.glb"""
import sys
import numpy as np
np.infty = np.inf  # pyrender 0.1.45 still uses the alias NumPy 2 removed
import trimesh, pyrender
tm = trimesh.load(sys.argv[1], force="scene")
scene = pyrender.Scene(bg_color=[0.35, 0.35, 0.38, 1.0], ambient_light=[0.4, 0.4, 0.4])
for g in tm.geometry.values():
    scene.add(pyrender.Mesh.from_trimesh(g, smooth=False))
pyrender.Viewer(scene, use_raymond_lighting=True, viewport_size=(1100, 800), window_title=sys.argv[1].split("/")[-1])
