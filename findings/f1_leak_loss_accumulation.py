"""Finding 1: memory leak from accumulating a loss tensor in an eval loop.

Symptom: memory grows every batch during validation until the job OOMs.
Cause:   `total += loss` keeps each batch's autograd graph, and with no
         backward() call, every saved activation of every batch stays alive.
Fix:     run eval under torch.no_grad() and accumulate loss.item().
"""
import torch
import torch.nn as nn

from mem import allocated_mb, pick_device, reset

BATCHES, BATCH, DIM = 10, 256, 4096


def make_model(device):
    torch.manual_seed(0)
    return nn.Sequential(*[nn.Sequential(nn.Linear(DIM, DIM), nn.GELU()) for _ in range(4)]).to(device)


def eval_loop(model, device, fixed: bool) -> list[float]:
    loss_fn = nn.MSELoss()
    total = 0.0
    readings = []
    ctx = torch.no_grad() if fixed else torch.enable_grad()
    with ctx:
        for _ in range(BATCHES):
            x = torch.randn(BATCH, DIM, device=device)
            loss = loss_fn(model(x), x)
            total = total + (loss.item() if fixed else loss)
            del x, loss
            readings.append(allocated_mb(device))
    return readings


def main():
    device = pick_device()
    model = make_model(device)
    base = allocated_mb(device)
    for name, fixed in [("before (total += loss, grad on)", False), ("after (no_grad + loss.item())", True)]:
        reset(device)
        growth = [round(r - base) for r in eval_loop(model, device, fixed)]
        print(f"{name}: live MB above weights after each batch = {growth}")
        reset(device)


if __name__ == "__main__":
    main()
