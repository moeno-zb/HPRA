"""Shared, side-effect-free resource accounting for benchmark trainers."""

import time

import torch


def parameter_counts(model):
    return {
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory(device):
    if device.type != "cuda":
        return {"peak_allocated_mib": None, "peak_reserved_mib": None}
    torch.cuda.synchronize(device)
    scale = 1024 ** 2
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / scale,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / scale,
    }


@torch.no_grad()
def latency_from_batches(forward, batches, device, warmup=3, measured=10):
    """Measure model-only latency. ``batches`` yields (args, batch_size)."""
    timings, samples = [], 0
    for index, (args, batch_size) in enumerate(batches):
        if index >= warmup + measured:
            break
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        forward(*args)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        if index >= warmup:
            timings.append(elapsed)
            samples += batch_size
    return {
        "timed_batches": len(timings),
        "timed_samples": samples,
        "total_seconds": sum(timings),
        "milliseconds_per_sample": (1000 * sum(timings) / samples) if samples else None,
    }
