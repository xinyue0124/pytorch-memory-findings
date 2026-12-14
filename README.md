# PyTorch memory findings

Three small, reproducible examples of common PyTorch memory problems: a leak, a delayed free, and unnecessary copies. Each one is written up the same way: **symptom, cause, proof, fix, check**.

The goal is to show how a memory finding can become something another engineer can run in under a minute and learn from.

## Results

Measured on an Apple M5 GPU (PyTorch 2.15, MPS backend). "Live MB" is memory held by live tensors (`torch.mps.current_allocated_memory()`, or `torch.cuda.memory_allocated()` on CUDA), not the allocator's cache.

| Finding | Before | After |
|---|---|---|
| 1. Leak: `total += loss` in an eval loop | +36 MB every batch, 360 MB after 10 batches | 0 MB growth |
| 2. Delayed free: last batch's logits still referenced | 198 MB live when the output layer runs | 2 MB |
| 3. Unnecessary copies: `torch.cat` inside a loop | 0.37 s, about 19.6 GB copied | 0.04 s, about 0.2 GB copied |

Each number repeated exactly across runs on this machine.

## Run

```bash
uv sync
cd findings
uv run python f1_leak_loss_accumulation.py
uv run python f2_delayed_free.py
uv run python f3_unnecessary_copies.py
```

Needs a CUDA GPU or an Apple Silicon Mac. `findings/mem.py` picks the device and reads live memory.

## Finding 1: leak from accumulating a loss tensor

- **Symptom:** during validation, memory grows every batch until the job runs out of memory.
- **Cause:** `total = total + loss` keeps a reference to each batch's loss tensor, and through it the whole autograd graph. Eval never calls `backward()`, so the activations saved for backward are never freed.
- **Proof:** live memory rises by exactly 36 MB per batch. That matches the graph: 9 saved tensors of 256 x 4096 fp32 values (4 MB each), the inputs of 4 linear layers and 4 GELUs, plus the output kept for the loss.
- **Fix:** run eval under `torch.no_grad()` and accumulate `loss.item()`, a Python number.
- **Check:** growth is 0 MB on every batch after the fix.

## Finding 2: delayed free of large logits

- **Symptom:** peak memory during the forward pass is higher than one batch needs.
- **Cause:** `logits` and `probs` from the previous batch are still held by loop variables while the next batch runs. They are dead in the program's logic, but Python frees them one iteration late, when the variables are reassigned.
- **Proof:** a forward pre-hook on the output layer reads live memory at the moment it runs. Before the fix it is 198 MB, which matches one batch of fp32 logits plus probabilities (98 + 98 MB). After the fix it is 2 MB.
- **Fix:** `del logits, probs` right after their last use.
- **Check:** the reading drops from 198 MB to 2 MB with the same outputs.

This is not a leak: memory does not keep growing. But out-of-memory errors happen at the peak, so a delayed free can crash a job that would otherwise fit.

## Finding 3: unnecessary copies from `torch.cat` in a loop

- **Symptom:** collecting embeddings gets slower with every batch.
- **Cause:** `all_emb = torch.cat([all_emb, emb])` allocates a new tensor and copies everything collected so far, on every step. Bytes copied grow with the square of the number of steps.
- **Proof:** for 200 batches of 1 MB, the loop copies about 19.6 GB in total, against 0.2 GB for a single final `cat`. Time drops from 0.37 s to 0.04 s.
- **Fix:** append each batch to a Python list and call `torch.cat` once at the end.
- **Check:** same final tensor shape, about 9x faster.

## Hypothesis, not verified

Without a sync after each step, the "before" version of finding 3 ran out of memory on MPS, even though the final tensor is only 200 MB. My hypothesis is that freed buffers cannot be reused until the GPU finishes the queued work that uses them, so the asynchronous queue keeps many old copies alive at once. I have not confirmed this, so both versions of the example sync after every step to keep the comparison fair.

## Limits

- Measured on Apple MPS, not CUDA. Sizes are small so each example runs in seconds; on a large model the same patterns cost gigabytes.
- Live memory is read at chosen points, because MPS has no peak-memory counter. On CUDA, `torch.cuda.max_memory_allocated()` would give the true peak.

## How this was built

I built this with Claude Code, an AI coding agent, as a short study project on GPU memory. The agent wrote and ran the code. Every number in this README comes from those runs, and each one repeated exactly. Where a result was not proven, like the out-of-memory behavior above, it is written as a hypothesis.
