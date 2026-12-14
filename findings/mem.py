"""Small helpers to measure live tensor memory on CUDA or Apple MPS."""
import time

import torch


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise SystemExit("Needs a CUDA or Apple MPS GPU: CPU memory is not tracked by these helpers.")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def allocated_mb(device: torch.device) -> float:
    """Memory held by live tensors (not the allocator's cache), in MB."""
    sync(device)
    if device.type == "cuda":
        return torch.cuda.memory_allocated() / 2**20
    return torch.mps.current_allocated_memory() / 2**20


def reset(device: torch.device) -> None:
    sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    else:
        torch.mps.empty_cache()


def timed(device: torch.device, fn) -> float:
    sync(device)
    start = time.perf_counter()
    fn()
    sync(device)
    return time.perf_counter() - start
