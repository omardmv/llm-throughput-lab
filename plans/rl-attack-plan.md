# RL attack plan (dense model)

Fill in during Module 8. One page max.

## Setup

- Hardware:
- Framework / rollout engine:
- Algorithm:
- Model size, prompt length, response length:

## Baseline

| Metric | Value |
|---|---|
| Tokens/sec (which kind?) | |
| Step time | |
| Time split: rollout / reward / train / weight sync | |
| GPU memory | |
| Reward, eval score | |
| Entropy, KL, response length | |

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

- Reward curve within:
- Eval score within:
- Watch for: entropy collapse, length explosion, mismatch growth
