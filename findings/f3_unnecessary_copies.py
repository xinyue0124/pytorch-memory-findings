"""Finding 3: unnecessary copies from torch.cat inside a loop.

Symptom: collecting embeddings gets slower with every batch.
Cause:   `all_emb = torch.cat([all_emb, emb])` allocates a new tensor and
         copies everything collected so far, every step. Total bytes copied
         grow with the square of the number of batches.
Fix:     append each batch to a Python list and call torch.cat once.
"""
import torch

from mem import pick_device, reset, sync, timed

STEPS, BATCH, DIM = 200, 256, 1024


def cat_every_step(device):
    all_emb = torch.empty(0, DIM, device=device)
    for _ in range(STEPS):
        emb = torch.randn(BATCH, DIM, device=device)
        all_emb = torch.cat([all_emb, emb])
        sync(device)  # same per-step sync in both versions, as a real loop that logs would have
    return all_emb


def cat_once(device):
    parts = []
    for _ in range(STEPS):
        parts.append(torch.randn(BATCH, DIM, device=device))
        sync(device)
    return torch.cat(parts)


def main():
    device = pick_device()
    step_mb = BATCH * DIM * 4 / 2**20
    copied_before = step_mb * STEPS * (STEPS + 1) / 2 / 1024
    copied_after = step_mb * STEPS / 1024
    for name, fn, copied in [("before (cat every step)", cat_every_step, copied_before), ("after (list + one cat)", cat_once, copied_after)]:
        reset(device)
        fn(device)  # warm up
        reset(device)
        seconds = min(timed(device, lambda: fn(device)) for _ in range(3))
        print(f"{name}: {seconds:.2f} s, about {copied:.1f} GB copied by cat")


if __name__ == "__main__":
    main()
