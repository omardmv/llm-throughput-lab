# Module 7: MoE SFT task (5h)

**Core question:** Why is MoE slower than its active parameter count suggests?

## Learn, in order

1. **Routing:** router scores each expert → token goes to top-k → output = weighted sum. Compute follows **active** params; memory follows **total** params.
2. **Expert parallelism:** experts live on different GPUs. Tokens travel there (dispatch) and back (combine) via all-to-all.
3. **Imbalance:** the slowest (most loaded) expert sets the step time for everyone.
4. **Balancing:**
   - Auxiliary loss: extra loss term pushing toward even load. Too strong hurts quality.
   - Bias method without an auxiliary loss (DeepSeek-V3): per-expert bias adjusted each step, used only for choosing experts.
   - Capacity limit: caps tokens per expert; extra tokens get **dropped** (hurts quality).
   - SFT detail: the router was trained in pretraining; your SFT data (e.g. mostly code) can skew it to a few experts. Options: small aux coefficient, or freeze the router.
5. **Systems wins:** grouped GEMM (all experts in one batched matmul) · overlapping all-to-all with compute · DeepEP · parallel folding (different layouts for attention and MoE layers) · FP8 expert matmuls.
6. **Packing:** concatenate examples to remove padding, but mask attention so examples don't see each other.

## Derive (before reading)

1. 64 experts, top-2. Fraction of expert params used per token?
2. All-to-all bytes per layer ≈ tokens × k × hidden × bytes, twice (dispatch + combine).
   4,096 tokens per GPU, k = 2, hidden 4,096, BF16. Bytes each way? Time over InfiniBand (~50 GB/s)? Over NVLink (~450 GB/s effective)?
3. 8 experts on 8 GPUs. Loads: 90, 85, 80, 75, 15, 10, 5, 0 tokens. Expert compute time is proportional to load. Efficiency vs perfect balance?
4. Batch of 8 sequences padded to 4,096; real lengths average 1,000. Fraction of compute wasted?

<details>
<summary>Check yourself</summary>

1. 2 / 64 ≈ 3% (plus shared experts and attention, which every token uses).
2. 4,096 × 2 × 4,096 × 2 = 64 MB each way. InfiniBand ≈ 1.3 ms each way (~2.6 ms both). NVLink ≈ 0.15 ms each way (~0.3 ms). So EP stays inside a node.
3. Total 360, perfect = 45 each. Step waits for 90. Efficiency = 45 / 90 = 50%.
4. 1 − 1,000/4,096 ≈ 76% wasted. Packing removes almost all of it.
</details>

## Classify every lever

| Lever | Systems (same math) or algorithmic (changes math)? |
|---|---|
| Grouped GEMM | |
| Overlap all-to-all with compute | |
| DeepEP dispatcher | |
| Better EP / TP / PP layout | |
| Sequence packing with correct masking | |
| FP8 expert matmuls | |
| Stronger aux loss | |
| Capacity factor / token dropping | |
| Freezing the router | |

## Read

- DeepSeek-V3 technical report, section 2.1.2 (load balancing without auxiliary loss)
- "Scalable Training of MoE Models with Megatron Core" (arXiv 2603.07685), sections 2–4
- Megatron Core MoE docs, "Best Practices" section
- HF blog: "Improving Hugging Face Training Efficiency Through Packing with Flash Attention 2"
- Optional: AMD Primus MoE training deep-dive (real all-to-all numbers), DeepEP repo

## Done when

- [ ] I can compute all-to-all cost and explain why EP stays inside a node.
- [ ] I can explain imbalance and 2 ways to fix it, with their quality risks.
- [ ] I can list 3 lossless and 3 lossy levers.

## My notes

