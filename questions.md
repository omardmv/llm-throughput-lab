# Questions

## Setup questions (ask before touching the environment)

See [modules/00-frame-the-task.md](modules/00-frame-the-task.md).

## The seven general questions (any throughput problem)

1. What exactly am I measuring? Is the baseline fair (same prompts, same output lengths)?
2. What's the bottleneck: memory bandwidth, compute, communication, or idle time? Did a profiler confirm it?
3. Is the GPU busy all the time? What is it waiting on?
4. What limits batch size? (Usually KV cache or activation memory.)
5. Am I doing work I don't need? (Repeated prefixes, padding, wasted rollouts.)
6. Did quality survive? Is this change lossless (systems) or lossy (algorithmic)?
7. What's the total speedup, not the part's? (Amdahl's law.) What's the next bottleneck?

## Practice: RL (dense)

1. What is the most expensive part of an RL training step? Why?
2. Why does rollout generation become the bottleneck?
3. Name 4 ways to raise rollout throughput. Which are lossless?
4. PPO vs GRPO: what's different, and why is GRPO cheaper?
5. What happens to throughput and quality if you increase rollout batch size?
6. How does response length affect throughput? What is the long-tail problem?
7. How would you overlap rollout generation and training?
8. What are stale samples in async RL? How do you limit or correct them?
9. Why do the rollout engine and trainer disagree on probabilities? What does TIS do?
10. How do you optimize GPU memory when policy, reference model and rollout engine share GPUs?
11. Which metrics prove a speedup didn't hurt reward or policy quality?

## Practice: MoE SFT

1. Why can MoE be slower than expected despite few active parameters?
2. How does top-k routing work?
3. What is all-to-all, and how many bytes does it move per layer?
4. What is expert load imbalance? What does it do to step time?
5. What is expert capacity? What happens when tokens exceed it?
6. Aux loss vs the bias method (no aux loss): how does each work, and what's the quality risk?
7. Why might SFT data skew a pretrained router?
8. How does expert parallelism work, and why does it stay inside a node?
9. How do you tell if the bottleneck is compute or communication?
10. How do you cut communication cost without changing routing?
11. How would you raise tokens/sec without changing the model architecture?
12. How do you pack sequences without hurting quality?

## Practice: fundamentals

1. Why can a GPU show 95% utilization and still be slow?
2. Memory-bound vs compute-bound: how do you tell, with numbers?
3. When choose DP over TP? When does communication outweigh compute?
4. What is MFU, and why use active params for MoE?
5. Throughput vs latency: can one rise while the other gets worse?
