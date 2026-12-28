# V.74: Legendre delay memory on actual public SHD events

Research-only. Primary source: Voelker, Kajić, Eliasmith, [Legendre Memory Units: Continuous-Time Representation in Recurrent Neural Networks](https://papers.nips.cc/paper_files/paper/2019/file/952285b9b7e7a1be5aa7849f32ffff05-Paper.pdf), NeurIPS 2019. Event-SSM context: [Scalable event-by-event processing of neuromorphic sensory signals](https://arxiv.org/abs/2404.18508). No trained LMU unit, full SSM, or neural hardware reproduction.

Implement the fixed order-8 Legendre delay state with continuous coefficients A_ij=(2i+1)/window times -1 for i<j, otherwise (-1)^(i-j+1); B_i=(2i+1)(-1)^i/window. Exact zero-order-hold discretization via augmented matrix exponential, FP32 state. Windows 144/72 ticks. 8×32 state 1,024 B, 288 B coefficients, spectral radii .96799/.93700. Compare actual native Laplace recurrence, detached antisymmetric/event-clock, and time histogram with identical 256 feature slots. Physical ticks are never skipped.

New balanced official SHD subset (160 train, 80 test, unseen test speakers), exclusions of eleven recorded prior sample inventories. 1,906,456 unique source events; 5,719,368 event presentations across 3 views; 103,680 actual native hippocampal local ticks. Base, onset delay (24 bins) and interior silence gap (12 bins), matched total duration and preserved nonempty input order. Native `DualHippocampus.tick` checked each tick, actual owner reset and hashed between views. Ridge hyperparameters/normalization selected using train speaker folds only; separate onset-augmented training. No test tuning.

| Memory / training | Base /80 | Onset /80 | Gap /80 |
|---|---:|---:|---:|
| Native Laplace clean | 36 | 7 | 35 |
| Native Laplace augmented | 33 | 33 | 31 |
| Antisymmetric clean | 38 | 17 | 34 |
| Antisymmetric augmented | 33 | 36 | 34 |
| Event-only clean | 28 | 28 | 28 |
| Event-only augmented | 31 | 31 | 31 |
| Legendre144 clean | 39 | 2 | 39 |
| Legendre144 augmented | 37 | 35 | 36 |
| Legendre72 clean | 18 | 3 | 14 |
| Legendre72 augmented | 2 | 27 | 7 |
| Histogram clean | 45 | 7 | 44 |
| Histogram augmented | 39 | 33 | 40 |

Long-window augmented Legendre improves worst-view raw count (35 vs 33 histogram, 31 native), but histogram has higher mean and clean results, and two-sample worst-view difference does not establish significance. Short window poorly retains the required past. Event-only preserves timing-insertion invariance at lower performance. Do not select or enable a default from this panel. Test transfer to a different actual event modality (V75) and detached idle-power numerical optimization (V77).

Reproduce command: `python tools/probes/deep_research_v_shd_legendre_memory.py --assets /tmp/lane-shd --prior ... --output-dir reports/research/shd_legendre_memory_v74` where `--prior` repeats V39 pilot/reserve, V40, V41 raw files and V47,48,49,50,52,55,56 inventory files. Raw contains exact recording inventory, calibration, all predictions and hashes; public assets Zenke Lab as in V39. Unit tests `tests/test_research_legendre_memory.py` 2 passed. No native language or energy claim.
