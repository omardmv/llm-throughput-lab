# Kaggle labs (free tier)

Hands-on experiments that fit Kaggle's free hardware. You build these yourself; each lab says what to measure and what the math predicts.

## What Kaggle gives you (checked Nov 2026)

- **GPU T4 x2**: two NVIDIA T4, 16 GB each. P100 was retired on 15 Sep 2026.
- **Quota**: ~30 GPU hours/week (one hour of T4 x2 = one hour of quota), resets Saturday 00:00 UTC.
- **Session**: up to 12 hours. ~29 GB RAM, 4 CPU cores, 20 GB saved disk.
- Check: `nvidia-smi`, quota in account settings.

## T4 numbers (use these in your derivations)

| | T4 | H100 SXM (likely task hardware) |
|---|---|---|
| FP16 Tensor Core math | ~65 TFLOP/s | ~989 TFLOP/s (BF16) |
| Memory bandwidth | ~320 GB/s | ~3.35 TB/s |
| Ops:byte ratio | ~65e12 / 320e9 ≈ 203 | ≈ 295 |
| Memory | 16 GB | 80 GB |
| GPU-to-GPU link | PCIe (no NVLink) | NVLink ~900 GB/s |
| BF16 / FP8 | no / no | yes / yes |
| FlashAttention 2 | no (Turing) | yes |

### T4 limits that change how you work

- **No BF16**: train in FP16 with loss scaling (`torch.amp` + `GradScaler`). FP16 can overflow; watch for NaN/Inf.
- **No FlashAttention 2**: use PyTorch SDPA (`attn_implementation="sdpa"`).
- **No FP8, no NVLink, no multi-node**: these levers you learn from math and papers, not from experiments.
- **vLLM on T4**: use `dtype="half"`. If a vLLM version refuses Turing GPUs, fall back to SGLang or Hugging Face `generate` for the batching lab.
- Models: stay at 0.5B–1.5B (e.g. Qwen2.5-0.5B / 1.5B). Full training of 1.5B in FP16 + Adam ≈ 1.5B × 16 bytes = 24 GB, so it won't fit one T4. Use 0.5B, LoRA, or shard across both T4s.

## Labs (~20h total, fits one week of quota)

| Lab | Module | Time | What you learn |
|---|---|---|---|
| L1 Decode batching curve | 1, 5 | 2h | Memory-bound decode; batching as the main lever |
| L2 KV cache limit | 2 | 1h | KV cache formula caps batch size |
| L3 Two-GPU communication | 4 | 1h | PCIe bandwidth; why NVLink matters |
| L4 Profile an SFT step | 3, 5 | 3h | MFU, padding waste, packing |
| L5 Tiny GRPO | 6 | 7h | RL time split, rollout levers, quality signals |
| L6 Toy MoE layer | 7 | 6h | Routing, imbalance, grouped compute, all-to-all |

### L1 Decode batching curve

- Qwen2.5-0.5B, FP16, one T4. Generate 256 tokens at batch 1, 2, 4, 8 … 256.
- Measure total tokens/sec. Plot it.
- **Predict first**: 0.5B × 2 bytes = 1 GB per decode step. 1 GB / 320 GB/s ≈ 3 ms, so ~300 tokens/sec at batch 1. Where should the curve flatten?
- Compare prediction vs measured. Explain the gap (KV cache reads, kernel overhead).

### L2 KV cache limit

- Same model. Raise batch × sequence length until out-of-memory (or read vLLM's reported KV cache capacity).
- **Predict first**: Qwen2.5-0.5B config (layers, KV heads, head dim from `config.json`) → bytes per token → max tokens in free memory.

### L3 Two-GPU communication

- `torch.distributed` with NCCL on both T4s. Time `all_reduce` and `all_to_all` for 1 MB … 1 GB tensors.
- Compute achieved GB/s. Compare to NVLink numbers. Redo Module 4's 16 GB all-reduce estimate with your measured bandwidth.

### L4 Profile an SFT step

- Qwen2.5-0.5B SFT (TRL `SFTTrainer`) on a small instruction dataset, FP16.
- PyTorch Profiler on a few steps: where does time go?
- Compute MFU with T4 peak (65 TFLOP/s).
- Run with padding vs `padding_free=True` (packing). Measure tokens/sec and check loss curves match.

### L5 Tiny GRPO

- TRL `GRPOTrainer`, Qwen2.5-0.5B-Instruct, GSM8K subset, verifiable reward (answer correct or not).
- Measure time split: generation vs training vs reward.
- Change one thing at a time: number of generations G, max completion length, vLLM generation on/off, batch size.
- For each change log: tokens/sec, step time, reward curve, response length, entropy/KL if logged.
- Classify each change as systems or algorithmic (see Module 6 table).

### L6 Toy MoE layer (build from scratch)

- Write your own MoE FFN in PyTorch: router + 8 experts + top-2.
- Measure expert load on real token embeddings. Is it balanced?
- Compare expert compute as a Python loop vs one grouped/batched matmul.
- Add an auxiliary balance loss; then try the bias method (DeepSeek-V3 style). Compare load and loss.
- Put 4 experts on each T4, dispatch tokens with `all_to_all`. Time dispatch + combine vs expert compute.

## Experiment log

Record every run in [experiments/](experiments/) using the template.
