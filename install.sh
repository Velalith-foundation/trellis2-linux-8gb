#!/usr/bin/env bash
# Install TRELLIS.2 (via the 8 GB fork) on Linux for an 8 GB NVIDIA GPU, GTX 10-series included.
# No sudo: Python, PyTorch and the CUDA toolkit all go under $TRELLIS_HOME.
#
#   TRELLIS_HOME=/data/trellis2 ./install.sh            # everything
#   ./install.sh --skip-models                           # code only
#
# Environment:
#   TRELLIS_HOME   where everything goes (default: ~/trellis2). Needs ~35 GB.
#   CUDA_ARCH      GPU compute capability, e.g. 6.1 (default: read from nvidia-smi)
#   JOBS           parallel compile jobs (default: 8; each nvcc job can use 2+ GB of RAM)
#   HF_TOKEN       Hugging Face token whose account has accepted Meta's DINOv3 licence (README: "Get DINOv3")
set -euo pipefail

TRELLIS_HOME="${TRELLIS_HOME:-$HOME/trellis2}"
JOBS="${JOBS:-8}"
SKIP_MODELS=0
[[ "${1:-}" == "--skip-models" ]] && SKIP_MODELS=1

# Pinned versions: the combination tested on a GTX 1070 Ti (see README).
FORK_REPO=https://github.com/IgorAherne/TRELLIS.2-stableprojectorz.git
FORK_COMMIT=e7252619396546b93bf1a3e1f9f0406218e195a6
CUMESH_REPO=https://github.com/JeffreyXiang/CuMesh.git
CUMESH_COMMIT=12289e1062f0603f2f0d0771b02e1395d247f26f
FLEXGEMM_REPO=https://github.com/JeffreyXiang/FlexGEMM.git
FLEXGEMM_COMMIT=9f2f050396be3cc48894d15ce308e9672a07c677   # last commit before the needs_grad API change the fork does not use
NVDIFFRAST_REPO=https://github.com/NVlabs/nvdiffrast.git
NVDIFFRAST_COMMIT=253ac4fcea7de5f396371124af597e6cc957bfae   # v0.4.0
TRELLIS2_REVISION=af44b45f2e35a493886929c6d786e563ec68364d   # microsoft/TRELLIS.2-4B
TRELLIS_V1_REVISION=25e0d31ffbebe4b5a97464dd851910efc3002d96 # microsoft/TRELLIS-image-large
CUDA_RUN=cuda_12.8.1_570.124.06_linux.run
CUDA_RUN_MD5=e281945bf4ea42788db29457ebc1e6ae
CUDA_URL=https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/$CUDA_RUN
UA="trellis2-linux-8gb-installer"

say() { printf '\n== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

command -v nvidia-smi >/dev/null || die "nvidia-smi not found: install the NVIDIA driver first"
command -v git >/dev/null || die "git not found"
command -v gcc >/dev/null || die "gcc not found (build-essential)"
CUDA_ARCH="${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')}"
[[ "$CUDA_ARCH" =~ ^[0-9]+\.[0-9]+$ ]] || die "could not read the GPU compute capability; set CUDA_ARCH"
ARCH_NUM=${CUDA_ARCH/./}

# PyTorch 2.8's CUDA 12.8 wheels start at sm_70: Pascal (6.x) needs the CUDA 12.6 wheels.
# Blackwell (10.x and up) needs CUDA 12.8 wheels.
if (( ARCH_NUM >= 100 )); then TORCH_CUDA=cu128; else TORCH_CUDA=cu126; fi
say "GPU compute capability $CUDA_ARCH -> PyTorch 2.8.0+$TORCH_CUDA, kernels built for sm_$ARCH_NUM"

mkdir -p "$TRELLIS_HOME"/{tools,downloads,ext,models/hf,cache}
cd "$TRELLIS_HOME"
export UV_CACHE_DIR="$TRELLIS_HOME/cache/uv" UV_PYTHON_INSTALL_DIR="$TRELLIS_HOME/python"
export HF_HOME="$TRELLIS_HOME/models/hf" HF_HUB_DISABLE_TELEMETRY=1

say "uv (Python and package manager), checksum-verified"
if [[ ! -x tools/uv ]]; then
	tag=$(curl -sSfL -A "$UA" https://api.github.com/repos/astral-sh/uv/releases/latest | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p')
	f=uv-x86_64-unknown-linux-gnu.tar.gz
	curl -sSfL -A "$UA" -o "downloads/$f" "https://github.com/astral-sh/uv/releases/download/$tag/$f"
	curl -sSfL -A "$UA" -o "downloads/$f.sha256" "https://github.com/astral-sh/uv/releases/download/$tag/$f.sha256"
	(cd downloads && sha256sum -c "$f.sha256")
	tar -xzf "downloads/$f" -C tools --strip-components=1
fi
UV="$TRELLIS_HOME/tools/uv"

say "CUDA toolkit 12.8.1 (compiler only, no driver), MD5-verified"
if [[ ! -x cuda-12.8/bin/nvcc ]]; then
	[[ -f "downloads/$CUDA_RUN" ]] || curl -sSfL -A "$UA" -C - -o "downloads/$CUDA_RUN" "$CUDA_URL"
	echo "$CUDA_RUN_MD5  downloads/$CUDA_RUN" | md5sum -c -
	# --nox11: without it the installer tries to open a terminal window when not run from one.
	sh "downloads/$CUDA_RUN" --nox11 --tmpdir="$TRELLIS_HOME/downloads" -- --silent --toolkit \
		--toolkitpath="$TRELLIS_HOME/cuda-12.8" --no-man-page --no-opengl-libs --no-drm
fi
export CUDA_HOME="$TRELLIS_HOME/cuda-12.8" PATH="$TRELLIS_HOME/cuda-12.8/bin:$PATH"

say "TRELLIS.2 8 GB fork at $FORK_COMMIT"
if [[ ! -d trellis2/.git ]]; then git clone -q "$FORK_REPO" trellis2; fi
git -C trellis2 checkout -q "$FORK_COMMIT"
git -C trellis2 submodule update --init --recursive -q

say "Python 3.11 environment and PyTorch"
[[ -x venv/bin/python ]] || "$UV" venv --python 3.11 venv
export VIRTUAL_ENV="$TRELLIS_HOME/venv"
"$UV" pip install --index-url "https://download.pytorch.org/whl/$TORCH_CUDA" \
	"torch==2.8.0+$TORCH_CUDA" "torchvision==0.23.0+$TORCH_CUDA"
# The fork's lock file is for Windows: everything in it but triton-windows (Linux PyTorch brings triton).
grep -viE '^#|^$|triton-windows' trellis2/requirements-lock.txt > downloads/requirements-linux.txt
"$UV" pip install -r downloads/requirements-linux.txt
"$UV" pip install --no-deps trellis2/whl/utils3d-0.0.2-py3-none-any.whl

say "Checking PyTorch can run kernels on this GPU"
venv/bin/python -I -c "
import torch
assert torch.cuda.is_available(), 'PyTorch sees no GPU'
x = torch.randn(1024, 1024, device='cuda', dtype=torch.float16); (x @ x).sum().item()
q = torch.randn(1, 8, 256, 64, device='cuda', dtype=torch.float16)
torch.nn.functional.scaled_dot_product_attention(q, q, q); torch.cuda.synchronize()
print('ok:', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"

say "Compiling the CUDA add-ons for sm_$ARCH_NUM ($JOBS jobs)"
export TORCH_CUDA_ARCH_LIST="$CUDA_ARCH" MAX_JOBS="$JOBS"
fetch() { # name repo commit
	[[ -d "ext/$1/.git" ]] || git clone -q "$2" "ext/$1"
	git -C "ext/$1" fetch -q origin "$3" 2>/dev/null || true
	git -C "ext/$1" checkout -q "$3"; git -C "ext/$1" submodule update --init --recursive -q
	# A build/ folder left by an earlier build at another commit gets packaged again: start clean.
	git -C "ext/$1" clean -xfdq; git -C "ext/$1" submodule foreach -q --recursive git clean -xfdq
}
fetch CuMesh "$CUMESH_REPO" "$CUMESH_COMMIT"
fetch FlexGEMM "$FLEXGEMM_REPO" "$FLEXGEMM_COMMIT"
fetch nvdiffrast "$NVDIFFRAST_REPO" "$NVDIFFRAST_COMMIT"
for src in trellis2/o-voxel ext/FlexGEMM ext/CuMesh ext/nvdiffrast; do
	echo "-- $src"
	rm -rf "./$src/build"
	pkg=$(basename "$src" | tr 'A-Z-' 'a-z_'); [[ $pkg == flexgemm ]] && pkg=flex_gemm
	"$UV" pip uninstall "$pkg" >/dev/null 2>&1 || true   # no stale files from an older version
	"$UV" pip install --no-build-isolation --no-deps "./$src" > "ext/build-$(basename "$src").log" 2>&1 \
		|| { tail -20 "ext/build-$(basename "$src").log"; die "building $src failed (log: $TRELLIS_HOME/ext/build-$(basename "$src").log)"; }
done

if (( SKIP_MODELS )); then say "Skipping models (--skip-models)"; exit 0; fi

say "TRELLIS.2-4B weights (MIT, ~15 GB)"
venv/bin/python -I -c "
from huggingface_hub import snapshot_download
snapshot_download('microsoft/TRELLIS.2-4B', revision='$TRELLIS2_REVISION')
# Its pipeline also loads one decoder from the first TRELLIS (MIT): fetch it now, not on first run.
snapshot_download('microsoft/TRELLIS-image-large', revision='$TRELLIS_V1_REVISION',
                  allow_patterns=['ckpts/ss_dec_conv3d_16l8_fp16*'])"

say "DINOv3 image encoder (Meta's DINOv3 licence)"
if [[ ! -f trellis2/MODELS/dinov3/model.safetensors ]]; then
	# DINOv3 is gated by Meta: each user accepts Meta's licence and downloads it with their own account.
	# Either pass HF_TOKEN, or put the files in $TRELLIS_HOME/trellis2/MODELS/dinov3 yourself and rerun.
	[[ -n "${HF_TOKEN:-}" ]] || die "DINOv3 is gated by Meta. Accept the licence at https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m, then rerun with HF_TOKEN=<your token>, or place the model files in $TRELLIS_HOME/trellis2/MODELS/dinov3 (see the README, \"Get DINOv3\")"
	venv/bin/python -I -c "
from huggingface_hub import snapshot_download
snapshot_download('facebook/dinov3-vitl16-pretrain-lvd1689m', local_dir='trellis2/MODELS/dinov3')"
fi

say "Done. Try: $TRELLIS_HOME/venv/bin/python $(dirname "$(readlink -f "$0")")/generate.py image.png 512 out/"
