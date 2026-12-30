# HMCE2 Wave 4 — Causal Spatiotemporal Credit Separation

**Experimental: not approved for integration/release.** Research branch
`multidemensionalHMCE2` only. Base Wave 3
`c02094b3eebf9cb1319b4f59ba46797292d34019`, Wave 4 implementation
`9818b47e78c1bc0576894f85623f3174f45f68f2`.

This is the aggregate research report. The full raw telemetry, per-token
native outputs, physical chemistry records, detailed logs and reproducible
analysis shards have been retained in the local research workspace, not
included in this publication pending separate authorization. No checkpoint,
BPE assets, master or integration branch altered.

## Native setup

[Protocol](PROTOCOL.md). Real disposable Flat, Coincidence SLL, 2 × 128
neurons, 50,257-token GPT-2 vocabulary, CPU PyTorch 2.16.0+cpu, one thread,
seeds 8311/8317, fixed 4 ms dwell. Four matched arms per seed: stock, Wave 3
typed, causal, cyclic phase sham. A→B training; native free generation on
train and held cases. Native EOS only; no target-conditioned inference.
Native runtime package SHA
`01e39c6a32bfd2c6a6854fe90ddd1a1a0a1e670cec609f15be5cf1d346152a8a`
(235 Python files). Each arm used 112 training ticks, for a total of 896.

## Aggregate native results after A→B

| Arm | First exact /16 | First two exact /16 | Full content+EOS /16 | Immediate EOS /16 | Train first two /8 | Held first /8 |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 7 | 4 | 0 | 9 | 4 | 0 |
| Wave 3 typed | 5 | 4 | 0 | 11 | 4 | 0 |
| Phase sham | 9 | 6 | 0 | 5 | 6 | 1 |
| Wave 4 causal | 10 | 9 | 0 | 0 | 8 | 2 |

The causal arm retains the same five previously correct two-token A
prefixes after learning B (5/5 conditional retention); this is not complete
content retention. Improvement over Wave 3 in partial prefix and early-EOS
suppression occurred on both seeds. No arm reached the complete native
acquisition criterion. Weak held generalization, repeated content and
premature or absent termination remain. Reduced immediate EOS may in part
reflect under-teaching closure.

## Mechanism and localization

- Qualified native update counts across both seeds: 46/48 stock, 45/48
  typed, 47/48 sham, 47/48 causal. Causal phase/contact receiver modifies
  actual final-winner Mesh credit and pre-existing physically assigned
  dendritic contacts; native projector teaching removes competing
  prior-phase feature components. Inference logits and default path unchanged.
- In the causal arm: 31/35 admitted Mesh proposals, 33/35 admitted readout
  proposals, and 76/280 basal contact proposals changed, with no measured
  proposal L2-budget violations. All seven branches received nonzero
  addressed basal proposals. Historical apical plateaus supplied zero
  eligibility in 280 calls; no apical learning success is claimed.
- The causal role-swap onset panel's median normalized raw-branch contrast
  0.2777 dropped to 0.0172 at branch drive. All four causal/sham onset pairs
  were eventless in the direct continuous-state diagnostic; the separate
  native free generation releases fast adaptation. This describes contrast
  compression, not isolated causal adaptation or semantic information loss.
- D7 reinstated prior occurrence traces for 6/8 trained sources and no held
  sources; same-owner D7-only removal showed no active onset readout
  benefit. This exact-source experimental ledger is not native checkpoint
  or generalized episodic memory. No durable attractor claim.

## Regression and disposition

- Exact same-owner rollback and no-grant independent free rows: 8/8 each.
- Wave 3 stock/typed discrete decision sequences reproduced: 52/52.
- All 12 new Wave 4 tests passed. Selected suite: 114 passed, 6 failed.
  The identical six batch-versus-sequential scalable event encoding tests
  failed on the exact Wave 3 parent source (234 Python files); no new
  failure in the selected suite. The pre-existing issue remains open.
- No GPU result is claimed.

**Decision:** qualify the experimental mechanism, not complete acquisition or
release. Keep opt-in and out of integration. Next: **Dendritic Contrast
Restoration & Phase-Conditioned Sequence Attractors** — isolate tonic branch
centering / plateau threshold / adaptation; factor Mesh, basal, readout and
D7; retain phase- and role-specific knowledge in native eligible contacts;
require free full content+EOS and held/continual retention.
