# Wave40 — seven independent directions, integrated review

Baseline `eaf2911e40064092ed7d88f0cdbca49d07b4c025`; source identity of the Wave40 runtime `7b5a39cf984ca2ff46b12d1575f3daea66b14611a71b39b259fda019fc48a274`. CPU PyTorch 2.6.0+cpu, Python 3.12. This is a new source identity, not a new G3 runtime-state identity. The Wave28b trainer, original G3/checkpoint and pinned previous verified runtime are untouched. All improvements were local CPU investigations; no new native GPU training or acceptance evidence.

## Independent work and results

| Direction | Result | Targeted CPU evidence |
|---|---|---|
| Action / orchestration | Invalid mutable budget and torn/preflight rejection preserve request; strict settlement flag; complex sensory admission; offline noise-bridge envelope | 132 passed + 7 diagnostic tests, 13 new red→green |
| Physical neurons, synapses | Dense real event admission, grouped host receipt, early attribution clipping, nested HetSyn two-phase admission, tiny resource recovery | 240 passed (70 new cases), 224/224 raw owner hashes |
| Chemistry | Stable long relaxation tails and tiny EC source, before-write kinetics and receipt admission, counter overflow, ordinary formulas preserved | 366 passed, 2 CUDA skipped, 27 red→green; 960/960 raw owner hashes |
| Memory | Prevent SWR/REM 4032 NaNs, exact DHT addresses, atomic Laplace clocks, acquisition-time NSM filtering, silent WM | 150 passed/1 skip, 14 red→green; 182/182 raw owner hashes. Wider suite had one independently reproduced baseline scene-replay failure, not promoted as green. |
| VTE | Exact raw score arbitration in SON and Flat; branch choice receipt, correct transaction rollback and deterministic ties | 12 new tests, wider 148 passed/2 skipped/one baseline legacy fixture fail; same tiny generation tokens/ticks and documented telemetry changes |
| DCC/ACL | Admit readiness and state before writes, explicit device ownership, integral reopening, extended elapsed clock precision only at stall | 85 passed/4 CUDA skips, 750/750 exact raw receipts; 26 baseline failures inc. new API case |
| Cortex hardware | Router real dtype/ID/ATP/ADO transport admission, CPU exact fixed winner histogram; external binary event archive | 53 passed/1 skip + 8 codec tests, 24 Mesh ticks matched; 84/84 offline codec roundtrips |

Note: targeted suites overlap; do not sum test counts. CPU owner-state equality is not full G3 validation and does not imply a native speedup for new admission checks.

## Research innovations, explicitly bounded

- External temporal binary event archive: select bitpack, sparse absolute indices, or sparse XOR innovations with periodic keyframes, exact masks/tick/source/checksum. T512×16×1×1024 synthetic p=.1 and persistence .95 achieved 6.23× vs framed bitset; persistence .8 achieved 1.71×. p=.01, persistence .95 achieved 45.64×. Exact boolean roundtrip 84/84; not G3 measured archive density, arbitrary float tensor compression or skipping physical ticks.
- CPU winner-zone telemetry histogram, same integer arithmetic: 1.07–1.46× isolated representative B1, B8 dense up to 3.80×. CPU ≥512 only; CUDA unchanged until profiled.
- Analytic bounded conditional continuous first-passage check for noisy action diffusion; fixed input and threshold, not live policy. Native-scale synthetic 1 ms endpoints just .0002 below threshold with hypothetical sigma .02 predict interval [.7059,.9116]; conditioned Brownian skeleton/bridge estimator [.81354,.81360] (sampling SE .00210). Native default sigma=0 stays unchanged. No probability of actual missed G3 events or performance gain claimed.
- Joint ACL×DCC closure mask not enabled: separate 25% plastic quotas can have zero intersection, so an explicit joint reserve and retention gate must be designed first. Experimental H2S→BCM/glutamine wiring remains a staged ablation hypothesis; baseline-neutral glutamine response must be normalized by nominal response to avoid accidental physiology change.
- Historical memory: exclude future acquisition explicitly; preserve source-valid time separately for future factual updates. The experimental trainer should not conflate a fact revision with organism forgetting.

See the seven individual Wave40 reports in this archive for methods, primary references, exact boundary evidence, synthetic limitations, and follow-up designs.

## Integrated gate

All nine added test files are included in GitHub Tests. Source/tests/probes compile; **5805** tests collected. Matched tiny native CPU 2×32 same seed: 12/12 full raw physical state and settlement receipt hashes, no projection, exactly identical to eaf2911 on the same Torch runtime. Local-regulator (80 steps) and legacy readout (30 steps) hash comparison also exact. See the included JSON receipts. Main/G3 identity is not interchangeable: exact G3 A–G preflight on new source remains required before that source may be used for native training evaluation.

Final integrated 219 CI selections (old set + nine Wave40 suites): **2863 passed, 8 skipped, 15 subtests passed**, 244.32 seconds; zero failures. No unsupported GPU or production performance claims. Parity receipt file SHA256 `072c7aea97360979de25289d4e83edb5871c5c9e67bf3a7ee3895a3d98fefb88`; regulator receipt SHA256 `bcda2b0d0a16de023ec163ab315e6d49f489da98e85744bf24331e48486350b6`.
