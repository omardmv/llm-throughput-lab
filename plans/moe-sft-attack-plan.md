# MoE SFT attack plan

Fill in during Module 8. One page max.

## Setup

- Hardware (GPUs per node, NVLink, InfiniBand):
- Framework:
- Model: total params / active params / experts / top-k / shared experts:
- Parallel layout (TP / PP / EP / DP / FSDP):
- Sequence length, batch size, packing on/off:

## Baseline

| Metric | Value |
|---|---|
| Tokens/sec | |
| Step time | |
| MFU (active params) | |
| All-to-all share of step | |
| Expert load (max / mean) | |
| Dropped tokens | |
| Padding fraction | |
| Loss, eval score | |

## Bottlenecks, ranked

1.
2.
3.

## Levers, ranked

| # | Lever | Systems or algorithmic | Expected gain | Quality check |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |

## Quality guardrails

- Loss curve within:
- Eval score within:
- Watch for: router collapse, dropped tokens, FP8/FP16 instability, packing leakage
