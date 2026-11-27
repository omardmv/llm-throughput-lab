# Module 6: RL task, dense model (5h)

**Core question:** Where does an RL step spend time, and which speedups keep the math the same?

## Learn, in order

1. **GRPO loop:** sample G answers per prompt → score with reward → advantage = (reward − group mean) / group std → clipped policy update + KL penalty. No value model, so cheaper than PPO.
2. **Cost split:** rollouts usually 70%+ of the step, then training, reward, weight sync.
3. **Rollout engine:** continuous batching · PagedAttention · prefix caching (G samples share one prompt) · speculative decoding.
4. **Long tail:** one very long rollout keeps GPUs idle while everything else is done. Fixes: async (AReaL), partial rollouts, speculative decoding for the tail.
5. **Scheduling:** synchronous vs asynchronous · colocated vs separate GPUs · cost of syncing new weights to the rollout engine.
6. **Mismatch:** rollout engine and trainer compute slightly different probabilities, so "on-policy" quietly becomes off-policy. Fix: truncated importance sampling (TIS). Staleness from async makes it bigger.
7. **Quality signals:** reward curve · eval score · entropy · KL · response length · mismatch metric.

## Derive (before reading)

1. GRPO, G = 8, prompt 1,000 tokens, answers 2,000 tokens average. Prompt tokens computed with vs without prefix caching, per prompt?
2. Batch of 256 rollouts. 255 finish by 2,000 tokens, one runs to 16,000. Assuming each token takes the same step time, what fraction of decode steps run with only one sequence?
3. Rollouts = 70% of step time. You make rollouts 2× faster. Whole step speedup?
4. Rollout engine says token "42" has probability 0.30, trainer says 0.27. Importance ratio? What does TIS do if the ratio is huge?

<details>
<summary>Check yourself</summary>

1. Without: 8 × 1,000 = 8,000 prompt tokens. With: 1,000. 8× less prefill.
2. Steps 2,001–16,000 = 14,000 of 16,000 steps (~88%) run with batch 1. GPU mostly idle.
3. Amdahl: 1 / (0.3 + 0.7/2) = 1 / 0.65 ≈ 1.54×.
4. 0.27 / 0.30 = 0.9. TIS caps the ratio at a constant C so one bad token can't blow up the gradient.
</details>

## Classify every lever

| Lever | Systems (same math) or algorithmic (changes math)? |
|---|---|
| Continuous batching | |
| Prefix caching | |
| Speculative decoding (exact verification) | |
| Async rollouts / staleness | |
| Quantized rollout engine | |
| Length clipping | |
| Fewer samples per prompt | |
| Dynamic sampling (drop prompts with all-same reward) | |

## Read

- Lambert, *RLHF and Post-Training Book*, ch. 6 Policy Gradients
- TIS blog: "Your Efficient RL Framework Secretly Brings You Off-Policy RL Training"
- AReaL paper: abstract + system design sections
- verl GRPO docs
- Optional: speculative decoding in RL rollouts (alphaxiv 2604.26779), μ-GRPO (arXiv 2605.17570), DAPO (arXiv 2503.14476)

## Done when

- [ ] I can draw the RL step timeline and mark where GPUs sit idle.
- [ ] I can classify every lever above and name the quality check for each.
- [ ] I can explain the mismatch problem and TIS to someone else.

## My notes

