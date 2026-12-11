"""CUDA FP32 single-frame forward profiling for the controlled backbone."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from campaign import build, sha


@torch.inference_mode()
def profile(arch, checkpoint):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = build(arch, "cuda:0").eval()
    identity = sha(checkpoint) if checkpoint else None
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    x = torch.zeros(1, 3, 512, 512, device="cuda")
    for _ in range(30):
        model(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measurements = []
    for _ in range(200):
        start = time.perf_counter()
        model(x)
        torch.cuda.synchronize()
        measurements.append(1000 * (time.perf_counter() - start))
    return dict(architecture=arch, parameter_count=sum(p.numel() for p in model.parameters()),
                checkpoint_bytes=checkpoint.stat().st_size if checkpoint else None,
                checkpoint_sha256=identity, weights="selected" if checkpoint else "initialization",
                latency_ms_median=statistics.median(measurements), latency_ms_sd=statistics.stdev(measurements),
                throughput_images_per_second=1000/statistics.mean(measurements),
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                timed_passes=200, warmup=30, precision="FP32", gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(profile(args.arch, args.checkpoint)))
