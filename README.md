# LLM Throughput Lab

Study plan and workbook for two tasks:

1. **RL on a dense model**: maximize training tokens/sec (rollouts + policy updates) without hurting reward, eval score or stability.
2. **SFT on an MoE model**: maximize training tokens/sec (routing, communication, GPU use) without hurting loss, eval score or stability.

The goal is to understand everything from first principles, as fast as possible.

## The one idea

Speed up the **same math** (systems optimization) before you **change the math** (algorithmic optimization).
Systems wins are easy to prove safe for quality. Algorithmic wins need real quality experiments.

## The loop (use for every change)

1. Baseline: tokens/sec, step time, MFU, memory, quality metrics.
2. Profile: where does time go? (compute, memory, communication, data, idle)
3. Hypothesis: "X takes Y% of the step."
4. Change one thing.
5. Benchmark against the baseline.
6. Check quality.
7. Keep it or revert, then repeat.

## Modules (do in order, ~25–30 hours)

| # | Module | Time | Done |
|---|---|---|---|
| 0 | [Frame the task](modules/00-frame-the-task.md) | 0.5h | [ ] |
| 1 | [GPU math: compute vs memory](modules/01-gpu-math.md) | 3h | [ ] |
| 2 | [Transformer cost](modules/02-transformer-cost.md) | 3h | [ ] |
| 3 | [Training memory](modules/03-training-memory.md) | 2h | [ ] |
| 4 | [Parallelism and communication](modules/04-parallelism-communication.md) | 4h | [ ] |
| 5 | [Measurement and profiling](modules/05-measurement-profiling.md) | 3h | [ ] |
| 6 | [RL task](modules/06-rl-task.md) | 5h | [ ] |
| 7 | [MoE SFT task](modules/07-moe-sft-task.md) | 5h | [ ] |
| 8 | [Put it together](modules/08-put-it-together.md) | 2h | [ ] |

## Layout

```
modules/       one file per module: core question, derive, read, done-when, your notes
plans/         one-page attack plans for each task (Module 8)
experiments/   log of every optimization experiment (template inside)
kaggle-labs.md hands-on labs sized for Kaggle's free T4 x2 (~20h of the 30h weekly quota)
resources.md   verified reading list, mapped to modules
questions.md   setup questions + practice questions for both tasks
```

## Rules for going fast

- Do the calculation in each module **before** reading. Reading then confirms what you worked out.
- Skip: CUDA kernel writing, multimodal inference, production/deployment topics.
- One concept at a time. If a module's "done when" fails, don't move on.
