# Module 5: Measurement and profiling (3h)

**Core question:** How do I prove where time goes?

## Learn

- **MFU** = (6 × N × tokens/sec) / (peak FLOP/s × number of GPUs). For MoE, N = **active** parameters.
- **Step time breakdown:** compute · communication · data loading · idle/synchronization.
- **Throughput ≠ latency.** Aggregate tokens/sec can rise while each sequence takes longer.
- **Tools:** PyTorch Profiler · Nsight Systems (`nsys`) for timelines · Nsight Compute for single kernels (rarely needed here) · DCGM for monitoring.
- In a timeline, look for: gaps (GPU idle) · communication kernels not overlapping compute · many tiny kernels (launch overhead).

## Derive (before reading)

1. 8B dense model, 8 × H100, training at 20,000 tokens/sec total. MFU?
2. MoE with 30B total / 3B active parameters, 8 × H100, 50,000 tokens/sec. MFU (with active params)? What if you wrongly used total params?

<details>
<summary>Check yourself</summary>

1. 6 × 8e9 × 20,000 = 9.6e14 FLOP/s. Peak 8 × 989e12 = 7.9e15. MFU ≈ 12%. Low, so something is wasting time.
2. 6 × 3e9 × 50,000 = 9e14. MFU ≈ 11%. With total params you'd get ~114%, which is impossible. That's why active params count.
</details>

## Hands-on (in llmSpeedPredictor)

Run the Ollama sweep at 1, 2, 4, 8, 16 concurrent requests. Plot tokens/sec vs concurrency.
Find where it stops rising. That's Module 1 on real hardware.

## Read

- Baseten 1.4 Measuring Latency and Throughput
- Baseten 4.5 Performance Benchmarking and Load Testing (incl. 4.5.3 Profiling)
- PyTorch Profiler docs (quick start only)

## Done when

- [ ] I can compute MFU for dense and MoE models.
- [ ] I can read a profiler timeline and name the bottleneck.

## My notes

