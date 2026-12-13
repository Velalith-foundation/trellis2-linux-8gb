# trellis2-linux-8gb

Run [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), Microsoft's image-to-3D model, on **Linux with an 8 GB NVIDIA GPU**, including the **GTX 10-series (Pascal)**.

Unofficial. Not affiliated with Microsoft or with the fork it builds on. Microsoft's own README asks for a 24 GB GPU and was tested on A100/H100. The [TRELLIS.2-stableprojectorz](https://github.com/IgorAherne/TRELLIS.2-stableprojectorz) fork fits 8 GB, but its installer is for Windows. This repo is the Linux route: one install script and one generation script, with every version pinned.

> **Status: in testing.** Verified so far on one machine (GTX 1070 Ti 8 GB, Ubuntu 24.04, driver 580). Timings are from real runs; loading the models adds about 95 s per run.

## Example: a GTX 1070 Ti from 2017

One image in, a textured 3D model out (GLB, ~47,000 triangles after export, 2K texture). Peak GPU memory was 2.7 GB.

| Input | |
|---|---|
| <img src="docs/images/wagon_input.png" width="260"> | Example image from Microsoft's [TRELLIS.2 repository](https://github.com/microsoft/TRELLIS.2) (MIT) |

**512, 12 sampling steps: 4.8 minutes with this repo's fp32 attention (30.5 minutes with the fork's defaults)**

![512, 12 steps](docs/images/wagon_512_12steps.png)

**512, 2 sampling steps (a fast draft).** The shape is there; the cloth cover and the wheels need more steps.

![512, 2 steps](docs/images/wagon_512_2steps.png)

Renders made with `bench/render_views.py` (pyrender, no nvdiffrast). The `bench/` tools need pyrender, which the install leaves out: `$TRELLIS_HOME/tools/uv pip install --python $TRELLIS_HOME/venv/bin/python pyrender`.

## What it does differently

| Problem on Linux / older GPUs | What this does |
|---|---|
| PyTorch 2.8's CUDA 12.8 wheels have no kernels below sm_70, so Pascal cards fail | Uses PyTorch 2.8's **CUDA 12.6** wheels (sm_50 to sm_90). Blackwell cards get the CUDA 12.8 wheels. |
| flash-attention needs Ampere; the xformers wheels start at Turing | Uses PyTorch's built-in **SDPA** attention (`ATTN_BACKEND=sdpa`) |
| Pascal has no bf16 | The fork converts bf16 weights to fp16 when loading |
| On Pascal, fp16 attention is ~20x slower than fp32 | Runs attention in fp32 on GPUs older than Turing: **6x faster overall**, same output, same memory |
| An earlier version of FlexGEMM breaks the fork | Pins FlexGEMM to the last compatible commit and builds every add-on from a clean tree |
| CUDA add-ons (CuMesh, FlexGEMM, o-voxel, nvdiffrast) ship only as Windows wheels | Compiles them for **your GPU's architecture only**, which is faster to build |
| Needs the CUDA toolkit, usually a sudo install | Installs CUDA 12.8.1 (compiler only, no driver) into the install folder. No sudo. |
| The default background remover, RMBG-2.0, is non-commercial | **Never loaded.** Give it images that already have a transparent background. |

## Requirements

- Linux x86_64, NVIDIA driver supporting CUDA 12.8 (driver 570 or newer), GPU with 8 GB or more, compute capability 6.0 or higher
- `git`, `gcc` (build-essential), `curl`
- About 35 GB of disk: weights 16 GB, CUDA toolkit 5 GB, Python environment 8 GB, downloads
- 32 GB of RAM recommended. Between stages the pipeline keeps idle models in system memory to save GPU memory.
- Don't run it while another program is using the GPU heavily (a game engine, a game)

## Install

```bash
git clone https://github.com/Velalith-foundation/trellis2-linux-8gb
cd trellis2-linux-8gb
TRELLIS_HOME=/data/trellis2 HF_TOKEN=hf_... ./install.sh
```

- `TRELLIS_HOME`: where everything goes (default `~/trellis2`)
- `HF_TOKEN`: your Hugging Face token, used only to download Meta's DINOv3 (see below)
- `JOBS=8`: parallel compile jobs. Lower it if you have less than 32 GB of RAM.
- `CUDA_ARCH=6.1`: override the detected compute capability

The script checks downloads (uv by SHA-256, CUDA by MD5), runs a small GPU test after installing PyTorch, and stops with the log path if a compile fails.

Tested from an empty folder on the GTX 1070 Ti: **about 11 minutes** with a fast connection, most of it downloads (about 20 GB) and compiling the four CUDA add-ons.

### Get DINOv3

TRELLIS.2 needs Meta's DINOv3 image encoder. Meta gates it, so each user gets it with their own account and accepts Meta's licence; this repo does not download it from anywhere else.

1. Sign in to [Hugging Face](https://huggingface.co) (a free account).
2. Open [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), read the DINOv3 licence and request access. Approval is usually quick; wait until the page lets you see the files.
3. Create a token with read access under [Settings → Access Tokens](https://huggingface.co/settings/tokens).
4. Run the install with it: `HF_TOKEN=hf_... ./install.sh`. The token is used for this one download and is not stored by the script.

Or download the files yourself (from the model page, or with `huggingface-cli download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir ...`) into `$TRELLIS_HOME/trellis2/MODELS/dinov3/` and run `./install.sh` without a token: it skips the download when `model.safetensors` is already there.

## Generate

```bash
export TRELLIS_HOME=/data/trellis2
$TRELLIS_HOME/venv/bin/python generate.py prop.png 512 out/
$TRELLIS_HOME/venv/bin/python generate.py prop.png 1024_cascade out/ --texture-size 2048 --faces 100000
```

Writes `out/prop_512.glb` and `out/prop_512.json` (timings, peak GPU memory). The input must be an RGBA image with a transparent background.

## Timings

GTX 1070 Ti 8 GB (Pascal, 2017), on a PCIe 2.0 x4 slot. Loading the models adds 80–95 s per run.

| Settings | Generate | Export | Peak GPU memory |
|---|---|---|---|
| 512, 12 steps, **fork defaults (fp16 attention)** | 30.5 min | 21 s | 2.7 GB |
| 512, 12 steps, fp32 attention (this repo's default on Pascal) | **4.8 min** | 18 s | 2.7 GB |
| 512, 24 steps, fp32 attention | 8.2 min | 20 s | 2.8 GB |
| 512, 48 steps, fp32 attention | 15.2 min | 19 s | 2.8 GB |
| 512, 8 steps, fp32 attention | 3.4 min | 19 s | 2.7 GB |
| 512, 6 steps, fp32 attention (good for props) | 2.9 min | 19 s | 2.7 GB |
| 512, 4 steps, fp32 attention | 1.9 min | 16 s | 2.7 GB |
| 512, 2 steps, fp32 attention (rough draft) | 1.1 min | 16 s | 2.6 GB |
| 1024_cascade, 12 steps, fp32 attention (sharper cloth and metal edges) | 53.3 min | 36 s | 4.4 GB |
| 1024_cascade, 12 steps, fp32 attention + per-size linear choice (the default on Pascal) | **50.7 min** | 37 s | 4.4 GB |

### Why it is 6x faster on GTX 10-series cards

The fork runs the models in fp16. On Pascal, PyTorch's fast attention kernels exist only for fp32: in fp16, attention falls back to a generic path on hardware that is weak at fp16 maths. Measured with `bench/precision.py` on the 1070 Ti: **390 ms in fp16 against 17 ms in fp32** for 4,096 tokens (16,384 tokens: 6.3 s against 0.3 s). `generate.py` therefore widens only the attention inputs to fp32 on GPUs older than Turing (`--attention auto`, the default); the weights stay fp16, so memory use does not change, and the result is the same model.

Tried and not helpful on this card: running the whole model in fp32 (fp32 matrix maths is not faster than fp16 here, and it doubles GPU memory), and pinned system memory for model swaps (on a PCIe 2.0 x4 link the transfer speed, ~1.5 GB/s, is the limit either way). Both stay available as `--precision fp32` and `--pin` for other setups.

### Linear layers: fp16 or fp32 per size

cuBLAS on Pascal is slower in fp16 than fp32 only for some large matrix sizes. With `--linear auto` (the default on GPUs older than Turing), `generate.py` times each linear-layer size once, in both precisions, and keeps the faster one; the bias is added separately, because fp32 matrix multiply with a bias takes a slow path on Pascal. At 512 it changes nothing (1 or 2 of 23 sizes pick fp32); at 1024_cascade 5 of 42 sizes pick fp32, about 5% faster. `--linear fp16` turns it off.

### Steps against quality

![Step sweep](docs/images/wagon_step_sweep.png)

512 against 1024_cascade, both 12 steps, fp32 attention, capped at 50,000 faces:

![512 against 1024](docs/images/wagon_512_vs_1024.png)

At 4 steps the cover is half formed and the wheels break apart; from 6 steps the wagon is complete; 8 and 12 add little.

More steps than the default, 12 against 24 against 48 (512, fp32 attention):

![12, 24 and 48 steps](docs/images/wagon_12_24_48_steps.png)

Past 12 the overall shape stays the same (46.6k, 46.8k, 47.7k triangles), but the extra passes refine the surface: crisper wood grain, cleaner metal bands and small trim details that 12 steps leaves out. The colours also shift a little (the cover goes from teal to grey-blue to pale grey). The time grows with the steps, so use 12 for quick props and 24 or 48 when the surface detail matters; 1024_cascade sharpens the geometry itself.

## Licences

This repo's scripts and renders: MIT (see `LICENSE`). The example input image is from Microsoft's TRELLIS.2 repository (MIT). What the script downloads keeps its own licence, and you are responsible for complying with it:

| Component | Licence | Note |
|---|---|---|
| TRELLIS.2 code and weights, TRELLIS-image-large decoder | MIT | |
| TRELLIS.2-stableprojectorz fork | MIT | |
| CuMesh, FlexGEMM, utils3d | MIT | |
| DINOv3 (Meta) | DINOv3 License | Commercial use allowed, with restrictions (trade controls, military use); read it |
| nvdiffrast (NVIDIA) | NVIDIA Source Code License | **Research or evaluation use only.** Used in the GLB export step. |
| RMBG-2.0 (BRIA) | BRIA licence (non-commercial) | Not downloaded, not used |

Because of nvdiffrast, the export step as it stands is for evaluation. Replacing it with MIT code is planned.

## Credits

Microsoft Research for TRELLIS.2; Igor Aherne for the 8 GB fork; Jianfeng Xiang for CuMesh and FlexGEMM; NVIDIA for nvdiffrast; Meta for DINOv3.
