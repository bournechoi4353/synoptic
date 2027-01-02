"""CUDA microbenchmark for projected SFT inference, not video throughput."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from .sft_registration import BumperPyramid, checkpoint_digests, project_batch


@torch.no_grad()
def profile(checkpoints, batch=24, repeats=25):
    if batch < 1 or repeats < 1 or not checkpoints:
        raise ValueError("expected checkpoints and positive batch and repeat counts")
    digests = checkpoint_digests(checkpoints)
    torch.manual_seed(42)
    images = torch.randint(256, (batch, 3, 240, 640), dtype=torch.uint8, device="cuda")
    uv = torch.rand(batch, 132 * 65, 2, device="cuda")
    models, results = [], []
    for index, path in enumerate(checkpoints, 1):
        models.append(BumperPyramid.restore(path, "cuda"))
        if index not in (1, len(checkpoints)):
            continue
        scale = torch.tensor([640, 240], device="cuda") // models[0].stride - 1
        views = {"radial_center": uv * scale}
        plate = images[:1] if any(m.foreground is not None for m in models) else None
        for mirror in (False, True):
            for _ in range(5):
                project_batch(models, images, views, mirror, center_pixels=views, background=plate)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            timings = []
            for _ in range(repeats):
                start = time.perf_counter()
                project_batch(models, images, views, mirror, center_pixels=views, background=plate)
                torch.cuda.synchronize()
                timings.append(1000 * (time.perf_counter() - start))
            results.append(dict(models=index, mirror=mirror, median_ms=median(timings),
                                min_ms=min(timings), max_ms=max(timings),
                                peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    return dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                cudnn=torch.backends.cudnn.version(), checkpoints_sha256=digests,
                batch=batch, repeats=repeats, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=25)
    torch.set_num_threads(2)
    print(json.dumps(profile(**vars(parser.parse_args()))))
