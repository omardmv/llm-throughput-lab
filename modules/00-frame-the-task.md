# Module 0: Frame the task (30 min)

**Core question:** What exactly is being optimized, on what, and what counts as "quality maintained"?

Answer these before studying. Unknown answers become questions for whoever assigned the task.

## Objective

- [ ] Which tokens/sec? RL: generated tokens/sec, or full RL step time? SFT: training tokens processed/sec?
- [ ] Aggregate tokens/sec, tokens/sec/GPU, or time-to-target-quality?
- [ ] Baseline number? Target number?
- [ ] Fixed GPU count?

## Hardware

- [ ] GPU type (H100, H200, A100, B200)?
- [ ] GPUs per node? NVLink or PCIe?
- [ ] InfiniBand between nodes?

## Workload

- [ ] RL: which algorithm (GRPO, PPO, other)? Model size? Rollout engine (vLLM, SGLang)?
- [ ] MoE: which architecture (number of experts, top-k, shared experts)?
- [ ] Sequence lengths? Batch sizes?
- [ ] Framework (verl, NeMo RL, Megatron, DeepSpeed, TRL)?

## Quality

- [ ] Which metrics decide quality (reward, eval benchmarks, loss curve)?
- [ ] What tolerance is allowed?
- [ ] How many runs to call an improvement real?

## Scope

- [ ] Only system settings, or also hyperparameters and algorithm?
- [ ] Can the model architecture change?

## My answers / notes

