#!/usr/bin/env python3
"""Measure the GPU operations TRELLIS.2 leans on, in fp16 and fp32, plus host-to-GPU transfer speed.
Tells you, for your card, whether running the models in fp32 beats fp16 (often true on Pascal),
and how much pinned system memory speeds up moving models on and off the GPU.

    $TRELLIS_HOME/venv/bin/python bench/precision.py
"""
import json, time
import torch
import torch.nn.functional as F

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


res = {"gpu": torch.cuda.get_device_name(0), "capability": ".".join(map(str, torch.cuda.get_device_capability(0)))}

# Linear layers of a 1.3B transformer: width 1536-2048, MLP x4, tens of thousands of tokens.
for n, k, m in [(16384, 1536, 6144), (16384, 6144, 1536), (32768, 2048, 2048)]:
    flops = 2 * n * k * m
    for dt in (torch.float16, torch.float32):
        a = torch.randn(n, k, device=dev, dtype=dt)
        w = torch.randn(m, k, device=dev, dtype=dt)
        s = bench(lambda: F.linear(a, w))
        res[f"linear_{n}x{k}x{m}_{str(dt)[6:]}_tflops"] = round(flops / s / 1e12, 2)
        del a, w

# Attention: heads 16 x dim 64 (1024 wide) and 24 x 64, sequence lengths seen at 512 and 1024.
for L in (4096, 16384):
    for h in (16, 24):
        for dt in (torch.float16, torch.float32):
            q = torch.randn(1, h, L, 64, device=dev, dtype=dt)
            s = bench(lambda: F.scaled_dot_product_attention(q, q, q), iters=5)
            res[f"sdpa_L{L}_h{h}_{str(dt)[6:]}_ms"] = round(s * 1000, 1)
            del q

# Moving 2.6 GB of weights (one 1.3B model in fp16) between system memory and the GPU.
nbytes = 1300_000_000 * 2
for pinned in (False, True):
    host = torch.empty(nbytes // 2, dtype=torch.float16, pin_memory=pinned)
    gpu = torch.empty_like(host, device=dev)
    s = bench(lambda: gpu.copy_(host, non_blocking=pinned), warmup=1, iters=3)
    res[f"h2d_{'pinned' if pinned else 'pageable'}_GBps"] = round(nbytes / s / 1e9, 2)
    s = bench(lambda: torch.empty_like(host).copy_(gpu), warmup=1, iters=2)
    res[f"d2h_newbuffer_{'pinned' if pinned else 'pageable'}_GBps"] = round(nbytes / s / 1e9, 2)
    del host, gpu
    torch.cuda.empty_cache()

print(json.dumps(res, indent=1))
