# V.77: binary-power idle advance of detached LMU state on actual audio/vision events

Research-only. Primary context: [Scalable Event-by-event Processing of Neuromorphic Sensory Signals With Deep State-Space Models](https://arxiv.org/abs/2404.18508); [Compute-in-memory implementation of state space models for event sequence processing](https://www.nature.com/articles/s41467-025-68227-w), Nature Communications 2025. These motivate asynchronous dynamics, not a hardware energy or latency claim.

For a zero-input interval k, x_{t+k}=A^k x_t. Precompute FP64 binary powers A^(2^b) up to bounded 4095 ticks; apply only powers for set bits. Full event step still costs one state product. Compare dense FP64 recurrence using the **same FP32 discretized A/B cast to FP64**, and ordinary FP32 LMU. Test actual official SHD and N-MNIST train recordings (20 each; no labels used), two windows72/144, original stream and added 256-bin interior plus 256-bin trailing idle. Actual native owner ticks independently continue **every physical bin**, including inserted silence. Restore full owner and check native clock increment each step. No native scheduler modification.

| Source / view | Actual native and logical ticks | Detached state products | Product reduction | Max FP32 difference | Max FP64 difference |
|---|---:|---:|---:|---:|---:|
| SHD base | 4800 | 3124 |34.9%|6.83e-7|1.22e-15|
| SHD long idle |25280|3194|87.4%|5.20e-7|3.33e-16|
| N-MNIST base |2880|2570|10.8%|3.63e-7|3.89e-16|
| N-MNIST long idle |23360|2650|88.7%|2.27e-7|1.77e-16|

56,320 actual native local ticks unchanged; 11,538 detached state products, ~79.5% fewer across this deliberately long-gap-heavy panel. **Not bit-exact FP32**. This only counts detached state products and excludes cache setup, input detection, native ticks and memory traffic. Cache per order-8 window 12×8×8 FP64 =6,144 B, including original A; 11 cache matrix products, 2,048 B FP64 state and 64 B B. Small original N-MNIST gaps provide little saving; large artificial gaps favor grouping. No wall-clock speed or energy claim. Could share immutable cache by exact geometry, but only after explicit attestation and measured amortization. Distinct from unsafe whole native skip.

Reproduce `python tools/probes/deep_research_v_idle_legendre.py --shd /tmp/lane-shd --nmnist /tmp/lane-nmnist --output-dir reports/research/idle_legendre_v77`. Unit tests `tests/test_research_idle_legendre.py` 2 passed. No source dataset redistribution or default activation.
