# Module 3: Training memory (2h)

**Core question:** Why does training need several GPUs even when the model fits on one for inference?

## Derive (before reading)

1. Mixed-precision training with Adam stores per parameter: BF16 weights, BF16 gradients, FP32 master weights, FP32 Adam momentum, FP32 Adam variance.
   Bytes per parameter?
2. An 8B model: total memory before activations? Fits on one 80 GB GPU?
3. Which of those states can be sharded across 8 GPUs, and what does each GPU then hold?
4. Activation recompute: what do you trade for what?

<details>
<summary>Check yourself</summary>

1. 2 + 2 + 4 + 4 + 4 = 16 bytes/parameter.
2. 8B × 16 = 128 GB. Does not fit. Need sharding.
3. ZeRO-1 shards optimizer states, ZeRO-2 also gradients, ZeRO-3 / FSDP also weights. Full sharding over 8 GPUs: ~16 GB each, plus activations.
4. Recompute the forward pass during backward instead of storing activations. About 33% more compute for much less activation memory.
</details>

## Key words

mixed precision · BF16 / FP32 · optimizer states · ZeRO-1/2/3 · FSDP · activations · activation checkpointing (recompute) · CPU offload

## Read

- Ultra-Scale Playbook: memory anatomy section, ZeRO section

## Done when

- [ ] I can estimate training memory for any model and say what to shard.
- [ ] I know why RL needs extra memory (policy + reference model + rollout engine KV cache).

## My notes

