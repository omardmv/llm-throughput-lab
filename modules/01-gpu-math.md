# Module 1: GPU math, compute vs memory (3h)

**Core question:** Is the GPU waiting on math or on memory?

## Derive (before reading)

1. An H100 SXM does ~989 TFLOP/s of dense BF16 math and reads ~3.35 TB/s from HBM.
   How many FLOPs must you do per byte read before compute becomes the limit?
2. Generating one token with batch size 1: each parameter costs 2 FLOPs (multiply + add) and 2 bytes (BF16).
   How many FLOPs per byte is that? Memory-bound or compute-bound?
3. Same with batch size B. At what B does it become compute-bound?
4. 8B model, BF16. How long does one decode step take at batch 1? Tokens/sec at batch 1? At batch 64?

<details>
<summary>Check yourself</summary>

1. 989 / 3.35 ≈ 295 FLOPs per byte (the ops:byte ratio).
2. 2 FLOPs / 2 bytes = 1 FLOP/byte. Far below 295, so memory-bound.
3. B FLOPs per byte. Compute-bound around B ≈ 300 (ignoring KV cache reads).
4. 16 GB / 3.35 TB/s ≈ 4.8 ms per step. Batch 1: ~210 tokens/sec. Batch 64: same 4.8 ms gives 64 tokens, ~13,000 tokens/sec.
</details>

## Key words

FLOPs (a count) vs FLOP/s (a rate) · HBM · memory bandwidth · arithmetic intensity · ops:byte ratio · roofline · Tensor Cores · memory-bound vs compute-bound

Note: `nvidia-smi` "GPU utilization" = % of time any kernel was running, not how much compute is used. 100% can still be slow.

## Read

- Baseten *Inference Engineering* 2.4.1 Ops:Byte Ratio and Arithmetic Intensity
- Baseten 2.4.2 LLM Inference Bottlenecks
- Baseten 3.1 GPU Architecture (compute, memory and caches)

## Done when

- [ ] I can explain why prefill is compute-bound and decode is memory-bound, using only the ops:byte ratio.
- [ ] I can estimate tokens/sec for any model size and batch size on an H100.

## My notes

