# Selective multi-branch integration — 2026-12-27 EET

**Purpose:** admit verified fixes and diagnostic tools, not switch experimental
physiology or merge researcher histories wholesale. Six independent reviewers
and a combined-base audit. Initial main
`1a055539cb67f38c68f983d349c4dc9464847e33`; inventory 38 branch refs (including main).
All source references below refer to the inspected pinned commits, not whatever
a moving branch may contain later. No private checkpoints, corpus, GPU job,
external decoder, weight installation on a production owner, or release claim.

## Selected

| Source | Selected subset | Evidence before combined gate |
|---|---|---|
| `codex/flat-tick-precision` [20e8f10](https://github.com/GitMaxer/lane1beta/commit/20e8f103cbac184647d66b1bab4f5d31ba336f6b) | Isolate native FP32 dendritic branch/cascade and NO convolution from ambient AMP. Widen legacy half physical plateau/BAC timers transactionally; retain FP64, existing admission and commit. No full chemistry accumulation policy. | Eight AMP assertions and two half-clock assertions failed before the selected correction; selected 235 passed, 2 skipped after. On ordinary default CPU 38/38 raw signatures exact; actual plateau threshold and NO state now match FP32 under tested CPU autocast. |
| Draft [PR #19](https://github.com/GitMaxer/lane1beta/pull/19), [d294eca](https://github.com/GitMaxer/lane1beta/commit/d294eca2f60f34e892a738390b01f4b366595cc5) | Pack existing exact scalar host reads in refractory dwell, multirate wakeup, Larkum/shield diagnostics; integer raw-zonal/final-source counts and forward credit flags in SLL. Retain per-frame GEMV, eventless masking, and reductions; mixed device integer transfer falls back to original individual reads. | 90/90 exact paired receipts; 12/12 native 3x128 CPU actual present/predict/learn scenarios, source/score/weight/state/RNG exact. 19 direct CPU tests, 11 CUDA tests unexecuted locally. Green upstream CI does not qualify changed native behavior. |
| [CAM #21](https://github.com/GitMaxer/lane1beta/issues/21), pinned [a70bf88](https://github.com/GitMaxer/lane1beta/commit/a70bf88b1eab4f8dd9ab7144e3b8aade59147f6e), and detached VIII/X diagnostics from [d761fd5](https://github.com/GitMaxer/lane1beta/commit/d761fd5a256ad280dfd2a8e87863c3ecede8fe7f) | Explicit detached D1–D12 references, genuine disposable CA3/STP CPU probes, bounded directional feasibility and family-heldout signed coherence. [Port README](../../tools/probes/cam_research/README.md). | 167 selected checks; full D1–D12 report, 12 CA3 cells, 12 STP cases, 144 stored directional reports reproduced. No additional native owner hook. |
| [Deep Research #20](https://github.com/GitMaxer/lane1beta/issues/20), pinned [481be6f](https://github.com/GitMaxer/lane1beta/commit/481be6f64ce6390fb69112989027d093670188ce) | Explicit CA3/DG/SLL, compact receipt-bound detached statistics, ancestry/version/provenance, matched wrapper and continual/retention diagnostics. [Port README](../../tools/probes/deep_research/README.md). | 68 focused checks, four standalone entry points. Limited 2x128 real native stock synthetic free outputs; positive and negative outcomes preserved. No live mode, query hook, protected owner or external logit path. |
| [ZANO #17](https://github.com/GitMaxer/lane1beta/issues/17), [0eebb7d](https://github.com/GitMaxer/lane1beta/commit/0eebb7d5d10e9bfe96dc213f953d10fdb8faa8ff) | Wave31 per-contact capacity accounting and Wave32 chronological association / balanced paired intervention diagnostics, with Wave40 clamp-free source/eligibility counterexample. [Port README](../../tools/probes/zano_research/README.md). | 81 focused checks, three actual disposable native CPU audits; no private G3 file reader and no delay or topology activation. |
| NeuroTrust [ebaf5eb](https://github.com/GitMaxer/lane1beta/commit/ebaf5eb90756c6328ff7a7bde9678f0dadc6ba75) | Wave41 native context atlas and Wave43 bounded detached self-education/fit diagnostic, never installs proposed weights. [Full review](NEUROTRUST_SELECTIVE_REVIEW_2026-12-27.md). | 33 focused + 17 subtests including native capture/rollback; six overlapping replay files in PR19 byte-identical to branch, not duplicated. |

No new owner attributes or new active physiology switch are introduced by this
promotion. Changes within `ziwago/` are confined to the two precision corrections
and exact host readback consolidation. They **change runtime_source_sha256**
even when ordinary state/output signatures are unchanged; re-pin any future
G3 candidate and perform applicable CPU end-to-end + actual GPU admission.
The frozen prior G3 experiment is distinct; its trainer packaging issue is not
fixed by this source integration. The `training/` tree remains unchanged.

## Deferred / remaining gates

- **PR #19:** do not wholesale merge. The unselected batched SLL GEMM changes
  numeric scores; Genesis homeostatic diagnostics move mean reduction to
  FP64, changing arithmetic; default-off fields and cue receipt keys change
  default raw state/receipt schema. On actual d294eca CPU, a malformed second
  zone row at tick4 of a size3 BitPackedDelayRing overwrites the slot for
  recorded tick1 before raising; old receipt now returns incorrect zeros.
  Fractional slot tick 1.9 coerces to 1; inactive/missing zones are conflated
  with observed silence. Fix transaction-before-write, strict metadata,
  zone observation identity and real owner clock; separately measure CUDA
  numeric and throughput parity, burst damping and actual learning.
- **CAM #21:** do not port active/context-owner scopes yet. Verified
  `copy_context()` during a CAM policy scope can later resurrect expired
  CA3 step overrides on the same core inside unrelated evaluation: the
  copied scope has no shared mutable revocation lease or transaction
  generation. Add revocation, nesting/copy/concurrency/exception tests.
  Detailed context capture needs explicit byte/cell budget and bounded
  per-query CA3 calls: 4096 rows of full G3 spikes plus 50,257 logits alone
  would be ~1.77 GiB before other arrays (estimate, not measured OOM).
  Phase X still 0/72 fresh paired opposite margins/free completions.
- **Deep Research #20:** live Flat, DHT, TDR/source/reliability hooks not
  selected; V8–V10 outside pinned V1–V7 request. V9 fixed-W marker
  transfer 167/220 but broad 0/5; V10 protected semantic scope gates 0/3
  (novel exact 17/132; mode pair both correct 1/66). Bind complete tokenizer
  and all judgment-only mode identities before profile transport; include
  meaning-changing/negation tests. No blanket lexical deletion.
- **ZANO #17:** capacity shadow can change native final source from -2 to 0
  with no native clamp loss; this is a dynamics intervention, not an exact
  optimization. First detected lag does not establish a unique peak.
  Wave36 isolated capture settlement lacks whole-Flat/G3/CUDA ownership
  proof. Latest Wave40c exact CPU candidate loses total lineage cost to
  Always baseline by +3.69% / +2.91% at two widths. Native-admission
  [396888b](https://github.com/GitMaxer/lane1beta/commit/396888bd511dbb8121e0cb31017c3ad7080db200)
  has seven-arm tiny negative role transfer; do not activate.
- **NeuroTrust:** Wave42 and 44–50 remain research. Wave49 all seven arms
  fail free exact for all four pairs; Wave50 0/2 onsets and 0/2 exact
  protected for all eight arms. No active replay scheduler or credit policy
  selected.
- **Adaptive physiology [ecaa513](https://github.com/GitMaxer/lane1beta/commit/ecaa51341c910b106ddfcab088540c651aca24aa):**
  18/18 independent compact-volume component tests and 192 synthetic
  16x1024 ticks with all five fields exactly equal; isolated CPU median
  349.475→298.174 µs. This is a promising later opt-in port; no combined
  owner integration, CUDA, or language evidence. Do not copy stale branch
  over current transactional and exceptional kinetics.
- Other branches: 26 strict ancestors (11 dot/*, nine engineering/*,
  four RFNL, H2S and volume) need no merge. Night Lab `8809b9e` 236/236
  native source blobs already identical to pre-integration main, 42/42
  squash-selected core files match 7f90db7; residual research probes not
  missing native fixes. Swarm `76e7c949` already selectively ported;
  residual raw reward FIFO, hard glial gates and kinetic/elapsed-time
  changes weaken current owner contracts. Ask-to-Test `8bb510e` is an
  independent results ledger, keep separate (#22).
- #22 verified native fresh CA3 short-token fallback and context aliasing
  (3-token output vocabulary, fresh 16x1024, not private G3). Main behavior
  must not be changed globally by simply dropping the length threshold.
  Require loss-aware short BPE/negation/name/multilingual cases and fresh
  same-scene opposing role, eventful EOS, heldout and positive retention.
  These experiments remain on their pinned independent ledger.

Keep all issues open for their unadmitted scope; no full private G3 trained
generation, language restoration, or GPU speedup claimed.

## Combined exact-base validation

Validated code/CI commit `2d352524c4b4c275448120302932ac7fa4ab590a`
(only the report and status pointer follow). CPU compilation and complete
collection succeeded, **7190 collected**, not all executed.
Exact CI CPU-contract selection: **3231 passed, 19 skipped, 32 subtests
passed, zero failures**; separate Night Lab: **1006 passed, zero failures**.
3 and 2 pre-existing/deprecation warnings respectively. Separate populations
are not claimed as 4237 independent unique cases. No CUDA execution; 11
additional skip entries represent selected CUDA controls rather than passes.

Compared complete JSON bytes from the same probe against exact old main:
38/38 ordinary native state/RNG/spike and direct Genesis/Mesh signatures,
90/90 scalar-receipt scenarios including ordinary 30, neuron 30, multirate
3, Larkum 12 and shield 15, and 12/12 native SLL present/predict/learn
scenarios (3x128, telemetry on/off, real event/silence) exact. These sets
overlap and are small CPU fixtures, not a full native G3 parity proof.
13 explicit disposable audit entry points ran successfully on the combined
runtime: 6 ZANO, 3 CAM including native CA3 and STP, 4 Deep Research
including actual stock native continual free scoring. See package READMEs
for reproduction. All core file changes are confined to:
`ziwago/core/dendrite.py`, `ziwago/chemistry/volume.py`,
`ziwago/core/neuron.py`, `ziwago/core/multirate.py`,
`ziwago/cortex/next16_core.py`, `ziwago/cortex/spiking_language.py`.
The Git training tree remains `7ae0bdab2877bd1266a15aef10f58aeb85085e34`.
Public checkout runtime-source SHA256 `8ac8481469d8156f9d54394e1e32a084d946cf411cf4dd843fb1138f7d4c2f95`.
This is not the privately materialized trainer runtime SHA. New G3 A–G
and end-to-end admission are required on the exact next trainer/runtime pin.

Local result hashes (CPU comparison output bytes; no protected state in Git):

```text
490fa0a78e5829b77803c465bf8b064f16c5b13a23221eed66d95c7197661188  final-native-parity.json
4edcb257c2945459476783370963c6d66787a114f375fa086fae1c4e435b4d2e  final-phase6-parity.json
32b0fcd9a90acc6f7b04d38d63d528ed4ddd23c632075e0658284c4b83674255  final-sll-parity.json
30829d7e50086def2ce9ce00f532e49dd9e8ca335951f5beb9395afd0d668864  audit_adaptive_horizon.json
e14cab475ea144cc20cc76a4c5771ceaf3239684cf33720fd60c6cad25400da5  audit_causal_genome.json
6b57e637e6e786fd0f1c17b0be88f5e5e30d504c2b9fb70215570e2dbfc6e3cb  audit_recurrent_transport.json
7df33c82d1390fad2ccd1f71999f6993c0c8491f0f1ad0e364dc39a7dabede00  audit_structural_repair.json
a4c37af4a0dd296b593a91a80cfc649ad047eb5073435bb678bf19a9e7745923  audit_wave40_intervention.json
93a19eea1b6d44769654c95e155ac2ab83e3cc5f7d00f550c0c766d6b584fe0a  audit_wave40_transport.json
5029874e936941e06d1a66602eb95eb710d6c6cbb69d5e9a15cfbc95f9473ad2  cam-ca3.json
af69f92d3367353b2d8bad707b99ba2ee89c8ef2b98c419cf5556340f5d40214  cam-reference.json
b5db975b0ca60d49151a8fe371311f762ab89e7c62999a21556862ad1b2c3a3d  cam-stp.json
191710c6c81a377a147220993010c27a1c1a26b600a3eb865970619732e44a7f  deep-ca3_native.json
f5bd0c185647c1ef3eff126cb99d85c2d31a250d4c286de3d590ff4c990c1cc8  deep-continual.json
86aec6e7af1d45019a1d7addc6bd99f642efed3aac6271b83d26a0c8b799b1c8  deep-dg_geometry.json
bc287bb91ca127f0cc7f2794fabc9483918d223e0ca3a7db145e25ff670b0850  deep-reference.json
```
