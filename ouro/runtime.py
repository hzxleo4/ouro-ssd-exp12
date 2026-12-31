"""Single-device runtime shared by timing and tracing experiments."""

import contextlib
import os
import subprocess

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ouro.common import GIB


def sync(gpu):
    if gpu:
        torch.cuda.synchronize()


def flash(a):
    if a.toy or a.attention == "auto":
        return contextlib.nullcontext()
    return sdpa_kernel(SDPBackend.FLASH_ATTENTION)


def device_check(a, env):
    if a.toy:
        torch.set_num_threads(1)
        env.update(device="CPU synthetic test", dtype="float32", attention="CPU SDPA")
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Check nvidia-smi and your PyTorch build. --toy is CPU-only."
        )
    device = torch.device("cuda", torch.cuda.current_device())
    prop = torch.cuda.get_device_properties(device)
    arch = f"sm_{prop.major}{prop.minor}"
    free, total = torch.cuda.mem_get_info()
    env.update(
        device=prop.name,
        arch=arch,
        dtype="bfloat16",
        torch_archs=torch.cuda.get_arch_list(),
        gpu_total_B=total,
        gpu_free_B=free,
        visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        attention=a.attention,
        allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"),
    )
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        env["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id,memory.total", "--format=csv"],
            text=True,
            timeout=5,
        ).strip()
    print(
        f"{prop.name} {arch} | {free / GIB:.2f}/{total / GIB:.2f} GiB free | "
        f"torch {torch.__version__}, CUDA {torch.version.cuda}",
        flush=True,
    )
    if arch not in env["torch_archs"]:
        print(f"Warning: {arch} absent from get_arch_list(). Testing actual kernels.", flush=True)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 support required")
    try:
        with flash(a):
            qkv = [
                torch.randn(1, 2, 128, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
                for _ in range(3)
            ]
            torch.nn.functional.scaled_dot_product_attention(*qkv, is_causal=True).sum().backward()
        sync(True)
    except RuntimeError as e:
        raise RuntimeError(
            "BF16 SDPA fwd/bwd failed. For B200 use a Blackwell-compatible CUDA "
            "wheel and driver. --attention auto is an explicitly different control."
        ) from e
    del qkv
    torch.cuda.empty_cache()
    return device
