# Module 2: Transformer cost (3h)

**Core question:** Where do FLOPs and memory go per token?

## Derive (before reading)

1. A model has N parameters. Roughly how many FLOPs per token for a forward pass? For training (forward + backward)?
2. KV cache bytes per token = 2 (K and V) × layers × KV heads × head dim × bytes per value.
   Llama-3-8B: 32 layers, 8 KV heads, head dim 128, BF16. Bytes per token? Per 4,000-token sequence?
3. 80 GB GPU, 16 GB of weights. How many 4,000-token sequences fit in the KV cache?
4. Same model with 32 KV heads (no GQA). How many fit now?
5. How does attention cost grow with sequence length in prefill? Per token in decode?

<details>
<summary>Check yourself</summary>

1. Forward ≈ 2N FLOPs/token. Training ≈ 6N (backward ≈ 2× forward).
2. 2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KB/token. 4,000 tokens = 512 MB.
3. ~64 GB free / 0.5 GB ≈ 125 sequences. This is the batch size limit.
4. 4× more KV per token, so ~31 sequences. GQA = 4× bigger batch.
5. Prefill: grows with length² (every token attends to every earlier token). Decode: each new token reads the whole KV cache, so cost per token grows linearly with length.
</details>

## Key words

attention · multi-head (MHA) · MQA · GQA · FFN · KV cache · prefill vs decode · context length · FlashAttention · embeddings · layer norm

## Read

- Baseten 2.2 LLM Inference Mechanics (2.2.1–2.2.3; skim 2.2.4 MoE)
- Baseten 2.5 Optimizing Attention

## Done when

- [ ] I can compute KV cache size and the maximum batch for any model config.
- [ ] I can explain why long reasoning rollouts get slower per token.

## My notes

