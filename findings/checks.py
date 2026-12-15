"""Run each finding and return structured results, for the MCP server and tests."""
import f1_leak_loss_accumulation as f1
import f2_delayed_free as f2
import f3_unnecessary_copies as f3
from mem import allocated_mb, pick_device, reset, timed

FINDINGS = {
    "leak_loss_accumulation": {
        "kind": "memory leak",
        "file": "findings/f1_leak_loss_accumulation.py",
        "symptom": "Memory grows every batch during validation until the job runs out of memory.",
        "cause": "`total = total + loss` keeps each batch's autograd graph alive. Eval never calls backward(), so every saved activation stays in memory.",
        "fix": "Run eval under torch.no_grad() and accumulate loss.item().",
        "metric": "live MB above weights after each batch",
    },
    "delayed_free": {
        "kind": "delayed free",
        "file": "findings/f2_delayed_free.py",
        "symptom": "Peak memory in the forward pass is higher than one batch needs.",
        "cause": "Loop variables still hold the previous batch's logits and probs while the next forward pass runs, so they are freed one iteration late.",
        "fix": "`del logits, probs` right after their last use.",
        "metric": "live MB above weights when the output layer runs",
    },
    "unnecessary_copies": {
        "kind": "unnecessary copies",
        "file": "findings/f3_unnecessary_copies.py",
        "symptom": "Collecting embeddings gets slower with every batch.",
        "cause": "`torch.cat` inside the loop copies everything collected so far on every step, so bytes copied grow with the square of the step count.",
        "fix": "Append each batch to a list and call torch.cat once.",
        "metric": "seconds for the collection loop (best of 3)",
    },
}


def run(name: str, variant: str) -> dict:
    """Run one finding in its 'before' or 'after' form and return the measurement."""
    if name not in FINDINGS:
        raise ValueError(f"unknown finding {name!r}; choose one of {sorted(FINDINGS)}")
    if variant not in ("before", "after"):
        raise ValueError("variant must be 'before' or 'after'")
    device = pick_device()
    fixed = variant == "after"
    if name == "leak_loss_accumulation":
        model = f1.make_model(device)
        base = allocated_mb(device)
        readings = [round(r - base) for r in f1.eval_loop(model, device, fixed)]
        del model
        reset(device)
        value = {"per_batch_mb": readings, "growth_mb": readings[-1]}
    elif name == "delayed_free":
        value = {"peak_mb": round(f2.measure(device, fixed))}
    else:
        fn = f3.cat_once if fixed else f3.cat_every_step
        fn(device)
        reset(device)
        value = {"seconds": round(min(timed(device, lambda: fn(device)) for _ in range(3)), 3)}
        reset(device)
    return {"finding": name, "variant": variant, "device": device.type, "metric": FINDINGS[name]["metric"], **value}
