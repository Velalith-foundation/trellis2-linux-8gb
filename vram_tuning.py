"""Tuning for 8 GB and older (Pascal) GPUs: use system memory well, pick the faster precision.

apply(pipe, resolution, precision="fp16" | "fp32", pinned=True)

- Drops the models the chosen resolution never runs (at 512, the 1024 models), saving system memory.
- pinned: each model's weights stay in page-locked (pinned) system memory for the whole run. Moving
  a model to the GPU is then one fast copy; moving it back is free, because the weights never change
  during generation, so the GPU copy is simply dropped. The fork's default re-copies every weight
  into new pageable memory on every move (~15 s per 1.3B model).
- precision="fp32": weights stay fp16 in system memory and are converted to fp32 on the GPU, one
  tensor at a time, so a 1.3B model needs ~5.2 GB of GPU memory and no extra system memory.
  Consumer Pascal cards (GTX 10-series) are slow at fp16 arithmetic; measure with bench/precision.py.
"""
import torch

# Models each pipeline type runs (from Trellis2ImageTo3DPipeline.run).
NEEDED = {
    "512": {"sparse_structure_decoder", "sparse_structure_flow_model", "shape_slat_decoder",
            "shape_slat_flow_model_512", "tex_slat_decoder", "tex_slat_flow_model_512"},
}

_LOW = (torch.float16, torch.bfloat16)


def _set_compute_dtype(module, dtype):
    """The models cast activations to `self.dtype`; point every such attribute at `dtype`."""
    for sub in module.modules():
        for key, val in list(vars(sub).items()):
            if isinstance(val, torch.dtype) and val in _LOW + (torch.float32,) and key.endswith("dtype"):
                setattr(sub, key, dtype)


def _make_swappable(module, precision):
    tensors = list(module.parameters()) + list(module.buffers())
    for t in tensors:
        host = t.data if t.data.device.type == "cpu" else t.data.cpu()
        if host.dtype == torch.bfloat16:
            host = host.half()
        t._vt_host = host.pin_memory()
        t.data = t._vt_host
    gpu_dtype = torch.float32 if precision == "fp32" else None
    if precision == "fp32":  # fp16: leave each model's own choice (some decoders run in fp32)
        _set_compute_dtype(module, torch.float32)

    def to_gpu():
        for t in tensors:
            d = t._vt_host.to("cuda", non_blocking=True)
            if gpu_dtype is not None and d.dtype in _LOW:
                d = d.to(gpu_dtype)
            t.data = d
        torch.cuda.current_stream().synchronize()
        return module

    def to_cpu():
        for t in tensors:
            t.data = t._vt_host  # the weights did not change: just drop the GPU copy
        return module

    def to(*args, **kwargs):
        dev = kwargs.get("device", args[0] if args else None)
        if dev is None:
            raise TypeError("vram_tuning: only device moves are supported on a swappable model")
        return to_gpu() if torch.device(dev).type == "cuda" else to_cpu()

    module.to, module.cuda, module.cpu = to, lambda *a, **k: to_gpu(), to_cpu


def fp32_attention():
    """Run attention in fp32 even when the model is fp16.

    On Pascal (GTX 10-series), PyTorch's fast attention kernels exist only for fp32; fp16 falls
    back to a generic path on hardware with weak fp16 arithmetic. Measured on a GTX 1070 Ti
    (bench/precision.py): 390 ms in fp16 against 17 ms in fp32 for 4,096 tokens, 16 heads.
    The weights stay fp16; only q, k and v are widened for the attention call itself.
    Both call sites in the fork look the function up at call time, so this wrapper catches them.
    """
    import torch.nn.functional as F
    if getattr(F.scaled_dot_product_attention, "_vt_fp32", False):
        return
    original = F.scaled_dot_product_attention

    def sdpa(q, k, v, *args, **kwargs):
        if q.dtype in _LOW and q.is_cuda:
            mask = kwargs.get("attn_mask")
            if mask is not None and mask.dtype in _LOW:
                kwargs["attn_mask"] = mask.float()
            return original(q.float(), k.float(), v.float(), *args, **kwargs).to(q.dtype)
        return original(q, k, v, *args, **kwargs)

    sdpa._vt_fp32 = True
    F.scaled_dot_product_attention = sdpa


def fp32_linear():
    """Pick fp16 or fp32 per linear-layer size, whichever this GPU runs faster.

    On Pascal, cuBLAS picks a poor fp16 kernel for some sizes: on a GTX 1070 Ti,
    16,384 tokens x 1536 -> 6144 takes 100 ms in fp16 and 63 ms in fp32, while most other sizes
    are equal or faster in fp16. So the first call of each size times both and remembers the winner.
    In fp32 the bias is added separately, because fp32 matmul-with-bias (addmm) takes a slow path
    on Pascal (200 ms for the layer above). Weights stay fp16 in memory; results match fp16.
    nn.Linear looks F.linear up at call time, so this wrapper catches every linear layer.
    """
    import torch.nn.functional as F
    if getattr(F.linear, "_vt_fp32", False):
        return
    original = F.linear
    choice = {}  # (rows, in, out, bias, dtype) -> True if fp32 is faster

    def wide(x, weight, bias):
        y = original(x.float(), weight.float())
        if bias is not None:
            y += bias.float()
        return y.to(x.dtype)

    def timed(fn, reps=5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        fn(); fn()
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    def linear(x, weight, bias=None):
        if not (x.dtype in _LOW and x.is_cuda) or torch.is_grad_enabled():
            return original(x, weight, bias)
        key = (x.numel() // x.shape[-1], weight.shape[1], weight.shape[0], bias is not None, x.dtype)
        use32 = choice.get(key)
        if use32 is None:
            use32 = choice[key] = timed(lambda: wide(x, weight, bias)) < 0.9 * timed(lambda: original(x, weight, bias))
        return wide(x, weight, bias) if use32 else original(x, weight, bias)

    linear._vt_fp32 = True
    linear._vt_choice = choice
    F.linear = linear


def needs_fp32_attention():
    """True on GPUs older than Turing (compute capability below 7.0)."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 7


def apply(pipe, resolution, precision="fp16", pinned=True):
    keep = NEEDED.get(resolution)
    if keep is not None:
        for name in [n for n in pipe.models if n not in keep]:
            del pipe.models[name]
    if pinned:
        for name, model in pipe.models.items():
            _make_swappable(model, precision)
    elif precision == "fp32":
        for model in pipe.models.values():
            model.float()
            _set_compute_dtype(model, torch.float32)
    return pipe
