"""Where does the time go? Runs generate.py with timers around each kind of work.

    TRELLIS_HOME=... python bench/profile_run.py <same arguments as generate.py>

Times (GPU-synchronised, so the run is a little slower than normal):
  - each pipeline stage (sample_sparse_structure, sample_shape_slat, ...);
  - inside them: attention, sparse convolution (split into neighbour lookup,
    gather, matrix multiply and system-RAM traffic), and model swaps.
Prints a table at the end and writes <out_dir>/profile_<resolution>.json.
"""
import collections, json, os, runpy, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TRELLIS_HOME = os.environ.get("TRELLIS_HOME", os.path.expanduser("~/trellis2"))
sys.path.insert(0, os.path.join(TRELLIS_HOME, "trellis2"))
sys.path.insert(0, REPO)
# Same settings generate.py makes; TRELLIS reads them at import, and we import it first.
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
os.environ.setdefault("HF_HOME", os.path.join(TRELLIS_HOME, "models", "hf"))
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.chdir(os.path.join(TRELLIS_HOME, "trellis2"))

import torch

totals = collections.defaultdict(float)   # exclusive seconds per category
counts = collections.Counter()
stack = []                                # [name, start, child_seconds]


def _enter(name):
    torch.cuda.synchronize()
    stack.append([name, time.perf_counter(), 0.0])


def _leave():
    torch.cuda.synchronize()
    name, start, child = stack.pop()
    dt = time.perf_counter() - start
    totals[name] += dt - child
    counts[name] += 1
    if stack:
        stack[-1][2] += dt


def timed(name, fn):
    def wrapper(*a, **k):
        _enter(name)
        try:
            return fn(*a, **k)
        finally:
            _leave()
    wrapper.__wrapped__ = fn
    return wrapper


# Pipeline stages.
from trellis2.pipelines import trellis2_image_to_3d as P
for m in ("get_cond", "sample_sparse_structure", "sample_shape_slat", "sample_shape_slat_cascade",
          "decode_shape_slat", "sample_tex_slat", "decode_tex_slat", "decode_latent"):
    if hasattr(P.Trellis2ImageTo3DPipeline, m):
        setattr(P.Trellis2ImageTo3DPipeline, m, timed("stage:" + m, getattr(P.Trellis2ImageTo3DPipeline, m)))

# Attention: wrap whatever F.scaled_dot_product_attention is after generate.py has set it up.
import torch.nn.functional as F
import vram_tuning
_orig_fp32 = vram_tuning.fp32_attention
def _fp32_then_time():
    _orig_fp32()
    F.scaled_dot_product_attention = timed("attention", F.scaled_dot_product_attention)
vram_tuning.fp32_attention = _fp32_then_time
_orig_sdpa = F.scaled_dot_product_attention
F.scaled_dot_product_attention = timed("attention", _orig_sdpa)  # replaced again if fp32 attention is on

# Model swaps.
_orig_swap = vram_tuning._make_swappable
def _swappable(module, precision):
    _orig_swap(module, precision)
    module.to, module.cuda, module.cpu = (timed("model swap", module.to), timed("model swap", module.cuda),
                                          timed("model swap", module.cpu))
vram_tuning._make_swappable = _swappable

# Model moves done by the fork itself (it moves each model to the GPU for its stage and back).
import torch.nn as nn
for m in ("to", "cuda", "cpu"):
    setattr(nn.Module, m, timed("model swap", getattr(nn.Module, m)))

# Dense layers, normalisation, ordinary (dense) convolutions.
for fn, cat in (("linear", "dense: linear layers"), ("conv3d", "dense: conv3d"), ("conv2d", "dense: conv2d"),
                ("layer_norm", "dense: norm"), ("group_norm", "dense: norm"), ("gelu", "dense: activations"),
                ("silu", "dense: activations")):
    setattr(F, fn, timed(cat, getattr(F, fn)))

# Sparse convolution, split into its parts. The fork's chunked conv calls these tensor ops,
# so time them only while inside the conv.
from trellis2.modules.sparse.conv import conv_flex_gemm as C
C.sparse_conv3d_forward = timed("sparse conv: other", C.sparse_conv3d_forward)
from flex_gemm.ops.spconv.submanifold_conv3d import SubMConv3dFunction as S
S._compute_neighbor_cache = staticmethod(timed("sparse conv: neighbour lookup", S._compute_neighbor_cache))

def _in_conv():
    return any(f[0] == "sparse conv: other" for f in stack)

for name, cat in (("mm", "sparse conv: matrix multiply"), ("addmm", "sparse conv: matrix multiply")):
    orig = getattr(torch, name)
    def make(orig=orig, cat=cat):
        t = timed(cat, orig)
        return lambda *a, **k: t(*a, **k) if _in_conv() else orig(*a, **k)
    setattr(torch, name, make())

_orig_setitem = torch.Tensor.__setitem__
_orig_getitem = torch.Tensor.__getitem__
_t_set = timed("sparse conv: gather", _orig_setitem)
def _setitem(self, idx, val):
    # buf[mask] = feats[idx] is the gather; output[a:b] = chunk is a copy (counted as gather too)
    return _t_set(self, idx, val) if _in_conv() and stack[-1][0] == "sparse conv: other" else _orig_setitem(self, idx, val)
torch.Tensor.__setitem__ = _setitem

_orig_cpu, _orig_to = torch.Tensor.cpu, torch.Tensor.to
_t_cpu = timed("sparse conv: system RAM traffic", _orig_cpu)
_t_to = timed("sparse conv: system RAM traffic", _orig_to)
torch.Tensor.cpu = lambda self, *a, **k: _t_cpu(self, *a, **k) if _in_conv() and stack[-1][0] == "sparse conv: other" else _orig_cpu(self, *a, **k)
torch.Tensor.to = lambda self, *a, **k: _t_to(self, *a, **k) if _in_conv() and stack[-1][0] == "sparse conv: other" else _orig_to(self, *a, **k)

# Run generate.py as if called directly.
t0 = time.perf_counter()
sys.argv = [os.path.join(REPO, "generate.py")] + sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    wall = time.perf_counter() - t0
    stage_total = collections.defaultdict(float)
    rows = sorted(totals.items(), key=lambda kv: -kv[1])
    print(f"\n== profile ({wall:.0f} s wall, incl. model load and export)")
    for k, v in rows:
        print(f"{v:9.1f} s  {100 * v / wall:5.1f}%  {counts[k]:7d}x  {k}")
    print(f"{wall - sum(totals.values()):9.1f} s  {100 * (wall - sum(totals.values())) / wall:5.1f}%           "
          "outside the pipeline (load, preprocessing, export)")
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "."
    res = sys.argv[2] if len(sys.argv) > 2 else "x"
    with open(os.path.join(out_dir, f"profile_{res}.json"), "w") as f:
        json.dump({"wall_s": round(wall, 1), "exclusive_s": {k: round(v, 2) for k, v in rows},
                   "calls": dict(counts)}, f, indent=1)
