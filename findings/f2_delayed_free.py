"""Finding 2: delayed free of large logits raises peak memory.

Symptom: peak memory during the forward pass is higher than one batch needs.
Cause:   `logits` and `probs` from the previous batch are still referenced
         by loop variables while the next batch's forward pass runs. They
         are dead in the program's logic but freed one iteration late.
Fix:     drop the references as soon as they are used (`del logits, probs`).
"""
import torch
import torch.nn as nn

from mem import allocated_mb, pick_device, reset

BATCH, DIM, VOCAB, STEPS = 512, 1024, 50_000, 4


def measure(device, free_early: bool) -> float:
    """Live MB above the weights at the moment the output layer runs."""
    torch.manual_seed(0)
    head = nn.Linear(DIM, VOCAB).to(device)
    samples = []
    # Read live memory at the moment the output layer runs: the forward-pass peak.
    head.register_forward_pre_hook(lambda m, inp: samples.append(allocated_mb(device)))
    reset(device)
    base = allocated_mb(device)
    top_tokens = []
    with torch.no_grad():
        for _ in range(STEPS):
            h = torch.randn(BATCH, DIM, device=device)
            logits = head(h)
            probs = logits.softmax(dim=-1)
            top_tokens.append(probs.argmax(dim=-1).cpu())
            del h
            if free_early:
                del logits, probs
    if not free_early:
        del logits, probs
    del head
    reset(device)
    return max(samples[1:]) - base  # skip the first batch: nothing to hold yet


def main():
    device = pick_device()
    for name, free_early in [("before (loop variables hold last batch)", False), ("after (del right after use)", True)]:
        print(f"{name}: live MB above weights when the head runs = {round(measure(device, free_early))}")
    one = BATCH * VOCAB * 4 / 2**20
    print(f"(one batch of fp32 logits = {round(one)} MB; logits + probs = {round(2 * one)} MB)")


if __name__ == "__main__":
    main()
