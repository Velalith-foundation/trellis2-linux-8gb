#!/usr/bin/env python3
"""Generate one textured 3D model (GLB) from an image with TRELLIS.2 on an 8 GB GPU.

    $TRELLIS_HOME/venv/bin/python generate.py image.png 512 out/
    $TRELLIS_HOME/venv/bin/python generate.py image.png 1024_cascade out/ --texture-size 2048 --faces 100000

The image must already have a transparent background (RGBA with real alpha). This script never
loads RMBG-2.0, the background remover TRELLIS.2 names by default: its licence is non-commercial.

Licences: TRELLIS.2 code and weights are MIT; DINOv3 is under Meta's DINOv3 licence. The GLB export
uses nvdiffrast, whose licence (NVIDIA Source Code License) allows research and evaluation use only.
Check that this fits what you do with the output.
"""
import argparse, json, os, sys, time

TRELLIS_HOME = os.environ.get("TRELLIS_HOME", os.path.expanduser("~/trellis2"))
FORK = os.path.join(TRELLIS_HOME, "trellis2")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("image")
ap.add_argument("resolution", choices=["512", "1024", "1024_cascade", "1536_cascade"])
ap.add_argument("out_dir")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--texture-size", type=int, default=2048)
ap.add_argument("--faces", type=int, default=50000, help="target triangle count of the exported mesh")
ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                help="GPU precision; fp32 can be faster on GTX 10-series (see bench/precision.py)")
ap.add_argument("--pin", action="store_true",
                help="keep weights in pinned system memory: much faster model swaps (see vram_tuning.py)")
ap.add_argument("--steps", type=int, default=None, help="sampling steps per stage (default 12; fewer is faster)")
ap.add_argument("--attention", choices=["auto", "fp16", "fp32"], default="auto",
                help="precision of the attention maths; fp32 is ~20x faster on GTX 10-series (auto: fp32 there)")
ap.add_argument("--linear", choices=["auto", "fp16", "fp32"], default="auto",
                help="precision of the linear layers' maths; fp32 is up to ~1.7x faster on GTX 10-series (auto: fp32 there)")
args = ap.parse_args()
image_path, out_dir = os.path.abspath(args.image), os.path.abspath(args.out_dir)
os.makedirs(out_dir, exist_ok=True)

# Older GPUs have neither flash-attention (Ampere+) nor the prebuilt xformers kernels (Turing+):
# PyTorch's own scaled_dot_product_attention works everywhere.
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
os.environ.setdefault("HF_HOME", os.path.join(TRELLIS_HOME, "models", "hf"))
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, FORK)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(FORK)  # the fork looks for MODELS/dinov3 relative to the working directory

import torch
from PIL import Image
from trellis2.pipelines import rembg


class NoBackgroundRemoval:
    """Stands in for RMBG-2.0 so it is never downloaded or run."""
    def __init__(self, *a, **k): pass
    def to(self, *a, **k): return self
    def cpu(self): return self
    def __call__(self, *a, **k):
        raise RuntimeError("the input image needs a transparent background (RMBG-2.0 is not used)")


rembg.BiRefNet = NoBackgroundRemoval

from trellis2.pipelines import Trellis2ImageTo3DPipeline
import o_voxel

img = Image.open(image_path).convert("RGBA")
if img.getextrema()[3][0] == 255:
    sys.exit("error: the image has no transparent pixels; cut out the background first")

stats = {"gpu": torch.cuda.get_device_name(0), "resolution": args.resolution}
t0 = time.time()
pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
pipe.cuda()
import vram_tuning
if args.pin or args.precision == "fp32":
    vram_tuning.apply(pipe, args.resolution, precision=args.precision, pinned=args.pin)
attn32 = args.attention == "fp32" or (args.attention == "auto" and vram_tuning.needs_fp32_attention())
if attn32:
    vram_tuning.fp32_attention()
lin32 = args.linear == "fp32" or (args.linear == "auto" and vram_tuning.needs_fp32_attention())
if lin32:
    vram_tuning.fp32_linear()
stats.update(precision=args.precision, pinned=args.pin, steps=args.steps or 12,
             attention="fp32" if attn32 else "fp16", linear="fp32" if lin32 else "fp16")
stats["load_s"] = round(time.time() - t0, 1)

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
steps = {"steps": args.steps} if args.steps else {}
mesh = pipe.run(img, pipeline_type=args.resolution, seed=args.seed, sparse_structure_sampler_params=steps,
                shape_slat_sampler_params=steps, tex_slat_sampler_params=steps)[0]
torch.cuda.synchronize()
stats["generate_s"] = round(time.time() - t0, 1)
if lin32:
    import torch.nn.functional as F
    ch = F.linear._vt_choice
    stats["linear_sizes_fp32"] = f"{sum(ch.values())} of {len(ch)}"
stats["peak_vram_gb_generate"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
stats["raw_faces"] = int(mesh.faces.shape[0])

mesh.simplify(16777216)  # nvdiffrast's limit
t0 = time.time()
glb = o_voxel.postprocess.to_glb(
    vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
    attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5] * 3, [0.5] * 3],
    decimation_target=args.faces, texture_size=args.texture_size,
    remesh=True, remesh_band=1, remesh_project=0, verbose=False)
name = os.path.splitext(os.path.basename(image_path))[0] + f"_{args.precision}{'_pin' if args.pin else ''}{f'_s{args.steps}' if args.steps else ''}{'_a32' if attn32 else ''}{'_l32' if lin32 else ''}"
glb_path = os.path.join(out_dir, f"{name}_{args.resolution}.glb")
glb.export(glb_path, extension_webp=False)
stats["export_s"] = round(time.time() - t0, 1)
stats["peak_vram_gb_total"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

json.dump(stats, open(os.path.join(out_dir, f"{name}_{args.resolution}.json"), "w"), indent=1)
print(json.dumps(stats, indent=1))
print("wrote", glb_path)
