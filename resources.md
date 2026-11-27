# Resources

★ = start here. All links checked Nov 2026.

## Basics (both tasks)

- ★ **Inference Engineering**, Philip Kiely (Baseten), free online: https://www.baseten.co/inference-engineering/book/
  Sections to read: 1.4, 2.2, 2.4, 2.5, 3.1, 3.2.1, 4.3.1–4.3.2, 4.5, 5.1, 5.2, 5.3.1, 7.2.1. Later: 5.4.2, 5.5.
- **The Ultra-Scale Playbook** (Hugging Face): https://huggingface.co/spaces/nanotron/ultrascale-playbook
  Memory anatomy, ZeRO, DP/TP/PP. Its expert parallelism section is thin.

## RL task (dense model)

Algorithm
- ★ **RLHF and Post-Training Book**, Nathan Lambert, ch. 6 Policy Gradients: https://rlhfbook.com/c/06-policy-gradients
- **Reinforcement Learning for LLMs: The Complete Guide**, Cameron Wolfe: https://cameronrwolfe.substack.com/p/llm-rl

Time split, sync vs async
- ★ **AReaL** (async RL, up to 2.77× faster): https://arxiv.org/abs/2505.24298
- **μ-GRPO** (how stale rollouts can get): https://arxiv.org/html/2605.17570v1

Rollout throughput
- ★ **Speculative decoding for RL rollouts** (NeMo RL + vLLM, 1.8×): https://www.alphaxiv.org/abs/2604.26779
- **BroRL** (more rollouts per prompt): https://developer.nvidia.com/blog/breaking-through-rl-training-limits-with-scaling-rollouts-in-brorl/

Quality
- ★ **TIS blog**, "Your Efficient RL Framework Secretly Brings You Off-Policy RL Training": https://fengyao.notion.site/off-policy-rl
- **DAPO** (length handling, dynamic sampling, entropy): https://arxiv.org/abs/2503.14476

Code
- ★ **verl**: https://github.com/verl-project/verl
- **TRL** (GRPOTrainer, SFTTrainer; good for Kaggle-scale labs): https://github.com/huggingface/trl

## MoE SFT task

Memory, layout, communication
- ★ **Scalable Training of MoE Models with Megatron Core**: https://arxiv.org/html/2603.07685v1
- ★ **Megatron Core MoE docs**, Best Practices: https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html
- **AMD Primus MoE training deep-dive** (real all-to-all numbers): https://rocm.docs.amd.com/projects/primus/en/latest/04-technical-guides/moe-training.html
- **DeepEP**: https://github.com/deepseek-ai/DeepEP

Load balancing
- ★ **DeepSeek-V3 technical report**, section 2.1.2: https://arxiv.org/abs/2412.19437

Packing
- ★ **Packing with Flash Attention 2** (HF blog): https://huggingface.co/blog/packing-with-FA2

## Hardware

- **Kaggle GPU tier** (T4 x2, quota): https://fastero.com/blog/kaggle-gpu
