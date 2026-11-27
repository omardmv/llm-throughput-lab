# Module 4: Parallelism and communication (4h)

**Core question:** What does each parallelism strategy send between GPUs, and what does that cost?

## Map

| Strategy | Splits | Communication |
|---|---|---|
| DP | the batch | all-reduce of gradients |
| FSDP / ZeRO-3 | weights, grads, optimizer states | all-gather weights, reduce-scatter grads |
| TP | each layer's matrices | all-reduce inside every layer |
| PP | layers into stages | send activations between stages |
| EP | MoE experts | all-to-all, twice per MoE layer (dispatch + combine) |

Bandwidth to remember: NVLink ~900 GB/s · PCIe Gen5 ~64 GB/s · InfiniBand ~50 GB/s per 400 Gb/s link.

## Derive (before reading)

1. Ring all-reduce time ≈ 2(N−1)/N × size / bandwidth.
   16 GB of gradients, 8 GPUs, ~450 GB/s effective NVLink. Time? Over PCIe?
2. TP does an all-reduce in every layer. Why must TP stay inside one node?
3. What is the "bubble" in pipeline parallelism, and what shrinks it?
4. When does communication outweigh computation?

<details>
<summary>Check yourself</summary>

1. 2 × 7/8 × 16 GB / 450 GB/s ≈ 62 ms. PCIe is 10×+ slower.
2. Many small, frequent collectives. Over InfiniBand they'd dominate the step.
3. GPUs idle while the pipeline fills and drains. More micro-batches (and interleaved stages) shrink it.
4. When bytes moved / bandwidth > FLOPs done / compute rate. Small per-GPU work + slow links = communication-bound.
</details>

## Key words

NCCL · all-reduce · all-gather · reduce-scatter · all-to-all · NVLink · PCIe · InfiniBand · overlap of communication with compute · pipeline bubble · micro-batch

## Read

- Ultra-Scale Playbook: data parallelism, tensor parallelism, pipeline parallelism, expert parallelism chapters
- Baseten 5.4.2 Expert Parallelism for Higher Throughput

## Done when

- [ ] I can say which collective each strategy uses and estimate its time.
- [ ] I can explain why TP and EP stay inside a node.

## My notes

