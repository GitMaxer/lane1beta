# Night Lab round 12 — exact snapshot and trace costs

**11:00 Sofia, 27 December 2026**. Exact base
`1c4a760c7f26fe6581be765cecfebda326ebfb00`;
integrated runtime candidate `cd4afc1afbfcb4540d7b8d3c0e9c1cd98ba789f5`.
CPU PyTorch2.6.0; actual reduced native owners, controlled fixtures, no GPU,
original G3 checkpoint, official trainer nor main changes. The focal
hypothesis is that exact observability/rollback can be made cheaper without
replacing full-state identity by approximate equality.

## Verified changes for later integration review

| Priority | Candidate | Primary evidence |
|---|---|---|
| 15 | Cold silent PDSR capture no longer demands nonexistent drive-time buffer | 6 actual cold route/observer combinations; 8/8 complete ordinary raw state, frame and receipt equality |
| 15 | Current-version tick snapshot chemistry structure must be complete | 12 prior-failing admission cases; 6 native A/B arms ×3 ticks/version exact |
| 13 | Deduplicate overlapping saved owner's before-image copy | 26→2 source copies in controlled overlap-heavy restore; exact alias identity and raw SHA |
| 13 | Legacy DHT omitted reverse cache must not inherit stale receiver map | Actual subsequent eviction no longer leaves orphan; 6/6 ordinary current-format exact |
| 11 | Exact long native zone receipt counters packed on CPU | 64 real physical frames isolated formatter 2.10× and2.69×; native full receipt/raw predicted scores exact |
| 11 | CPU FP64 zone chemistry receipt stack then cast | 4→2 temporary allocations; exact raw FP32 receipt, no owner alias |

- [Cold silent voltage capture](round-12-voltage.md): actual baseline cold
  MoE tick1 with zero input and capture requested throws missing drive-time
  weight buffer. Cold PDSR/all-post-closed path correctly does not produce
  effective weights. Exact-zero drive is the only permitted empty-selector
  fallback; any nonzero or nonfinite drive still rejects missing buffer.
  Default unobserved physical path unchanged. 58 targeted including12 new.
- [Chemistry](round-12-chem-snapshot.md): removing a native root field such as
  phase_elapsed_ms causes successful old restore to delete data; missing
  saved `V20ChemState.da_phasic` silently reads dataclass default0 instead
  of actual -0.05. Current-version exact tick restore/export now require
  complete root and native nested config/state field structure; present
  malformed values still roundtrip for forensic recovery, generic legacy
  loader remains unchanged. 15 dedicated structural tests with12 actual
  prior red, five extra exact packing/alias cases; additional targeted
  suites40/40 and141/141+6 subtests. Actual native awake/NREM→REM/physical
  .5ms chemistry gap, six arms,18 ticks/version, signed-zero ADO and raw
  phasic DA exact (separate packing tests include signed-zero ATP).
  Structural check ~19.88µs; paired snapshot export5.193→5.473ms noisy,
  **not** a performance gain. Correctness gate.
- [Overlap](round-12-snapshot.md): existing eager
  `setdefault(id(saved), saved.detach().clone())` clones a whole already
  memoized tensor on repeated visits. Preserve one copy for each actual
  saved owner, not one per storage (overlapping views distinct). Actual
  internal public restore seam clone calls [1,8]→[1,1] with seven repeated
  references, raw SHA and destination version deltas [1,1] equal. At 24
  repeated 1MiB aliases, 26→2, removes24MiB **copy traffic**, not a proven
  peak-memory reduction. Isolated paired25.668→6.113ms4.20×;
  overlap-heavy tiny full restore168.595→124.613ms1.35×, excludes
  transactional disk backups. 4 new tests including3 prior red, broad
  six-file64 pass1 skip. Ordinary no-overlap path unchanged except
  membership check.
- [Memory](round-12-memory-snapshot.md): source portable DHT legacy image
  lacks optional reverse map, receiving old graph IDs10/11 incorrectly
  inherited map even though incoming source graph IDs0/1. Actual capacity
  eviction creates orphan1→0. Candidate clears only absent receiver
  attribute on legacy source, native graph reconstructs it on demand.
  Restored SHA equals exact portable source, no orphan. Current present
  source remains exact; present-but-stale source still leaves orphan and is
  separately deferred, no field exclusion or weakened digest. 4 new tests
  (2 prior red),171 prior-focused+1 skip. Independent root correction:
  probe's initial graph mapping had been aliased with later mutation;
  deep-copying diagnostic receipt then rerunning both versions confirms all
  original conclusions with accurate pre-eviction graph. Corrected whole
  six ordinary raw records SHA48c62ca9...
- [Long speech receipt](round-12-language-trace.md): exact integer
  aggregation of already-owned CPU boolean rasters/exposure, ≤64 frames
  and ≤4MiB raster pack each chunk, short <32 and noncanonical fallback
  keep original loop, no omission/ownership change or sampling. Actual
  64-frame formatter1.513→.720ms2.10× then .718→.267ms2.69×.
  Independent combined formatter .958→.459ms2.09×. Actual native capture
  twice same owner 6 positions all eventful,40 physical ticks,36 complete
  physical frames, exposure[36,36], spiking[12,12]; exact same native scores,
  features, receipt and raw restored state. Root rerun same-owner exact;
  batch and zone evidence SHA match prior, absolute anchor/receipt digest
  differ across isolated process initializations (not a weakened check).
  11 new tests after threshold control, 25 prior.
- [CPU packing](round-12-chem-snapshot.md): native physiology FP64 CPU
  ATP/ADO/load vectors stack before one FP32 cast; detached independently
  owned output. Optional/mixed dtype/CUDA fallback old path. Actual helper
  microbenchmark 16-zone CPU16.675→10.272µs, paired1.609×26/32; root
  independent paired1.269×26/32 (14.326→11.929µs), both report
  isolated operation only. No chemistry arithmetic or model changes.

## Lossless observation/transport experiments (not adopted)

- [Active-zone physical voltage and separate FF attribution](round-12-voltage.md),
  score14: eight genuine Integrated physical ticks including silence,
  wake/sleep and dormant zones. Actual native physical post-step D/A/S
  potential arrays distinct from full query-observer FF contribution arrays
  and source sampled pre-reset spiking rows. Inactive not observed, never
  equated with zero. Tick8 input and current contribution both zero but
  6,211 historical contribution coordinates nonzero on actual spikes.
  Full typed exact8/8 roundtrips; raw tensor1,203,360B + JSON30,178B →
  complete losslessly compressed packets378,658B. No full G3 compression,
  latency, GPU or total membrane causal attribution claim. Native sample-only
  receipt remains explicitly sample-only.
- [Full archive storage-aligned XOR](round-12-checkpoint-compression.md),
  score14: 14/14 complete current-format native snapshots, 12 actual physical
  ticks across 3×64 and4×128. Exact full archive bytes, typed logical digest,
  owner restore and clock on every snapshot. Zero-padding/offset delta alone
  actually larger than independent zlib keys because archive metadata shifts.
  Storage member alignment with unchanged metadata and original byte stream
  yields 26.9/26.1% fewer bytes than already-compressed L1 keyframes,
  or27.7/27.1% L6; all frame headers charged. Whole chain raw/key/aligned
  L1 23.946/8.389/6.133MB and73.808/17.763/13.125MB. Initial delta slightly
  larger; hybrid chooses smaller, periodic keys necessary for recoverability.
  Explicit parent and target SHA, output cap, corruption/truncation/trailing
  checks; alias, view, signed-zero and NaN bits preserved in tests. No
  production codec; prototype materializes full archives/byte buffers,
  bounded128MiB, cannot imply G3 viability or peak-memory reduction.
  Primary format sources in linked subreport (PyTorch serialization, Gorilla
  VLDB2015, RFC1950).
- [DHT reverse cache exclusion only diagnostic](round-12-memory-snapshot.md):
  actual source graph archive bytes reduced4.57–5.91% n128/512/1024, but
  largest timing worsened324.1→427.21ms under shared contention. Snapshot
  identity changes, explicit migration contract required, **not adopted**.
- [Structural destination support hoist](round-12-language-trace.md): measured
  1.02×/2.03×/.93×/.70× at3/6/17/64, no robust gain; not adopted.
  Short packed receipt formatter <32 likewise not used. No cumulative
  end-to-end speedup by multiplying isolated timing ratios.

## Handoff question for Round 13 (not evidence of a new trainer)

Wave28b rejected joint local response models because routes switched under
actual paired interventions; ordinary frozen labels did not generalize
outside a narrow prefix chart. R12 exact archives make repeated independent
physical captures and audit possible; they do not themselves improve language.
Next offline experiment should distinguish a smooth event-stratum secant
from a route/spike switching finite response. Pin each anchor, intervention
and prefix; compare value-only versus directional-response fitting on
**held-out directions, held-out prefixes and stable/changed native receipt
strata**, not random frame splits. Report coverage/abstention, actual
discrete support, native paired read/logit residuals, and predicted vs actual
margin gain at matched bounded axes. No inference-time forced routes, no
foreign teacher-projected input or replacement runtime. The hypothesis is
conditional, so no claimed gradient for discrete event changes and no
optimization of original weights without an independently accepted gate.

Primary reading to guide the next round:
- [Physics-aware training, Wright et al., Nature 2022](https://www.nature.com/articles/s41586-021-04223-6):
  separates physical forward evidence from model-estimated derivative.
  Here the proposed external twin is calibrated on disposable native
  observations, not in-life mass learning.
- [Sobolev training, Czarnecki et al., NeurIPS 2017](https://arxiv.org/abs/1706.04859):
  match response values plus independently observed directional derivative
  targets where meaningful; discrete route changes instead require separate
  measured finite differences/strata.
- [Saltation matrices, Kong et al.](https://arxiv.org/abs/2306.06862):
  hybrid jumps affect sensitivity; continuous-time saltation assumptions
  must not be imported as if verified for our fixed discrete ticks.
- [Derivative-free trust-region methods, Conn et al.](https://epubs.siam.org/doi/10.1137/1.9780898718768.ch10):
  measured agreement of local and true objective should constrain radius.
  Classical fully-linear assumptions do not establish convergence across
  native route switches.
- [PADD, ICML 2026](https://proceedings.mlr.press/v306/peng26l.html):
  path-aligned distillation from dense teacher to MoE suggests studying
  native route-conditioned alignment, not copying a dense teacher's route
  or redesigning the organism. No result transferred from this paper.

## Integration gate

- **3,816 passed, 8 skipped, 15 subtests passed**, one pre-existing pytest
  deprecation warning, exit0, elapsed487.01s. Selected cumulative CPU gate:
  284 selectors (219 workflow CPU selectors + all dedicated R01–12
  tests); previous3,753 +63 R12 cases (4 overlap,12 archive transport,11
  native receipt format,4 memory,12 voltage,20 chemistry). Tests include
  regression negatives, ordinary controls, offline codec and parity cases;
  not 63 independent defects. No double-counting targeted subsets. Minimal
  CI-style SciPy exclusion and OMP/MKL threads2, torch2.6.0 CPU.
  `git diff --check` and Python compileall passed. This is the selected
  gate, not a claim that every legacy repository test passed.
- Root independent combined [receipts](round-12-independent.json):
  original and combined archive SHA, complete runtime state SHA and
  each codec byte count match **14/14** across separate runs;
  [combined timing evidence](round-12-byte-delta-combined.json).
  All 8 actual voltage physical/native ordinary and receipt evidence
  rows reproduce byte-identically including full observer state;
  chemistry six paired native A/B arms reproduce byte-for-byte; overlap
  raw expected/candidate SHA1681d5d3…, clones[1,1], version deltas and
  alias identities match. The corrected memory probe 6/6 ordinary
  raw records exactly equal base and combined candidate, explicit
  prior red orphan reproduced. Root independent long formatter2.09×;
  native 40-tick capture exact within owner, batch/zone hashes equal
  prior. No SHA exclusions in any runtime restore guard.
- **104 ranked entries** cumulative; 11 new rows (6 verified code
  candidates, 2 offline compression/observation diagnostics, 1
  verified but unresolved stale-source cache diagnostic, 2 deferred/
  rejected optimization rows). Priorities do not certify GPU or useful
  language generation. Main, original G3 weights, trainer and GPU
  remain unchanged. Round13 scheduled 11:30 Sofia, external response
  twin/teacher alignment as separate offline science only.
