# Wave29 cumulative organism audit — 2026-12-26

Baseline: `8a72a35d61ef28ba2d6b034c5c26d9f3a27a8234`. Scope: independently reproduced implementation defects and exact/protocol-level improvements from previous waves, not an unrestricted new training method. Original master checkpoint, G3 state, token vocabulary, physical topology, role basis and learned weights are not modified by the source update. CPU evidence is not G3 language or reintegration evidence.

## Reconciliation of earlier waves

- Wave11 exact Mesh eligibility and lifecycle diagnostics: already ancestor `bbe5317`; Wave12 snapshot/replay provenance/physical zone capture `f30c20f`; Wave13 native F0, EOS diagnosis, CA3 identity and tile batching `ddad329`; Wave14/15 trained-slot tools, matched pilot, native trace & corpus machinery (`2411ac0`, `187da13`, integrated `1c451f1`). No duplicate implementation or rewrite.
- Wave21 BPE preparation transaction correction `c638db7`; prior audit pending credit at evaluation entry, decoder tie order, projector support `ab61de0`; training layout and CI `cfbc0e5`; representation-ceiling and RF-NL diagnostics PR #3–6 (`af84638`, `b1068d8`), active-vocabulary rounding safeguard `c127625`. All preserved. Wave23/24 strict preflight passed at the old exact runtime source; not a substitute for revalidation under this source.
- Wave26–28 regression fixes and conditional performance improvements integrated below. Each independently tested on actual CPU production code wherever applicable, then exercised in a combined contract run. Synthetic quantitative research is a design input, not a basis for a native release.

| Finding | Disposition | Scope |
|---|---|---|
| Signed zero mismatch on torch.equal rollback; NaN payload | Fixed | Raw byte comparisons, including bounded strided views and disk restore verification. No SHA schema weakening. |
| Invalid/late failed restore loses pending SLL credit | Fixed | Public restore boundaries require same-loop quiescence. Read-only scoring issues no teaching receipt; nested suppression local to exact receiver. Actual eventful learn after rejected restore tested. |
| Int16 replay and sleep lifetime counters wrap | Fixed | Saturate before increment, preserve storage dtype and native eligibility. |
| Nonfinite tagged replay cue/factor accepted | Fixed | Reject before mutation. |
| Pre-Mesh cue tie/NaN differs between paths | Fixed | Same finite FP32 score/key policy, bounded deterministic cutoff. |
| Equal-order-independent state SHA, different PPR result | Fixed | Canonical accumulation and tie/parent order, real graph paths. |
| DHT malformed write can evict old record | Fixed | Prevalidate address geometry/metadata before replay and DHT mutations. |
| Memory repair can steal valid episode ID and evict links | Fixed | Reserve explicit ownership before migrating legacy, leave contested/capacity cases unresolved and report. |
| Disconnected ranked IDs presented as multi-hop path | Fixed | Only actual linked path, separately ranked outputs. |
| Irrelevant cue can throw on corrupt zero-overlap query | Fixed | Zero-share sensory fallback; meaningful indexed onset must have usable finite nonzero query. |
| Theta gate bypass through explicit concepts | Fixed | Associative recall follows documented theta gate, ungated query remains diagnostic. |
| Corpus case variants share record key | Fixed | Versioned exact native input identity, disjoint checks; collision-free legacy key policy supported, invalid collisions rejected. |
| Teacher-forced route differs from native free generation | Disclosed and regression tested, separation retained | Capture protocol is pinned in receipt, no silent equivalence or implicit change to historical science. Production-aligned replay across branch commit, adaptation, FO, SON still requires its own controlled protocol and preflight; see archived protocol note. |
| Retention 0→0 can be called a pass; calibration count mistaken for exposure | Optional stricter plan + explicit diagnostic | Positive baseline floor and physical zone minima; old receipt semantics remain comparable, never imply prior knowledge when baseline unproven. Rolling exposure already exists in TRACE-FIRST. |
| Strided runtime hashing row-by-row overhead | Fixed | Same canonical SHA byte stream, bounded blocks; shape/dtype/bit-pattern regressions. |
| Unchanged native slot installation increments tensor versions | Fixed | Skip only already independently validated byte-identical slot, post-install and final full/hash checks unchanged. |
| Pool A full sort and dictionary postings overhead | Fixed | Exact query-local integer histogram and tie-aware cutoff with fallback; no persistent cache. |
| Pool B finite cosine ties | Fixed | Stable lower-column tie policy, bounded native top-k threshold, verified original failing test. |
| Packed frame evidence host sync overhead | Experimental opt-in | CPU parity demonstrated, CPU default speed not consistently improved; reference remains default. CUDA/G3 parity and measured benefit pending. |

## Deliberate deferrals, not discarded ideas

1. CA3 raw confidence vs cleanup fallback: real divergence, but distinct admission policy may be intentional. Do not remove scientific fallback until native comparison and documented contract. Clause before/after ablation, VSA role annotation vs native raw, criticality local heuristic vs measured multistep branching estimator likewise need causal scientific proof. Existing `push_local_columns` compatibility path is not a validated branching estimator and should not be presented as one.
2. New surrogate pathways (observability, response-derivative matching, closed-loop role/recovery, cross-tokenizer distillation, exact tangent/dual, robust residual geometry, bitemporal semantics and new module types) are research hypotheses/tools, not native architecture changes. Keep outside living cycle. Existing RF-NL solvers are available external diagnostic arms; no implicit install or replacement. Full G3 slot/free-generation/retention evidence needed.
3. Approximate DHT multi-index and PPR residual stopping: recall/capacity and approximation behavior changes require native coverage and graph error tolerance, not only synthetic improvements.
4. Backup reuse, cross-device snapshot hashing, fused STP/PDSR, ANN-to-SNN, fused CE, CUDA parallelization and compiler backend: no verified strict G3 GPU performance gain. Backup reuse especially requires byte integrity, owner/version, exceptional rollback and exact same-anchor tests. No unsupported CUDA kernel or FP16 native physics adopted. External full Flat trainer already has explicit FP16 paths (T4 lacks native BF16 tensor cores); no changing native precision by assumption.
5. The synthetic Wave28 1200-case corpus and prior corpora are diagnostic/training assets outside repository; no changes to dataset provenance or master checkpoint. No full-scale training or live self-learning authorized/run in this integration.

For next GPU experiment: pin new runtime-source SHA separately from original G3 runtime-state SHA and checkpoint SHA; execute A–G preflight under strict determinism on original same organism, stop on first failure; then evaluate actual free raw generation, EOS/content, genuine retention, x, and physical event coverage. Do not conflate CPU contracts with native G3 success.

## Independent component checks before integration

- Memory 143/143; plasticity 81 initial and 53 final (47 new, 12 baseline negative-control failures reproduced); language/corpus 51/51; restore 6/6 new and 71/72 broader (one unchanged baseline mock failure confirmed); exact performance 44/44 and TDR tie 41/41; handoff evidence 22/22. These suites overlap and are not additive.
- Exact strided FP32 2048×2048 transpose SHA benchmark: old 2048 transfer pieces vs new 2, same SHA, unisolated shared CPU median 1030 ms→69 ms (~14.85×); not a G3 timing. Pool A independent benchmark V50257 prefix1 83.21→11.87 ms and prefix12 427.39→31.76 ms; shared CPU measurements, not end-to-end. Packed capture CPU timing was not consistently favorable, hence opt-in only.
- Existing unrelated fixture failures reproduced on baseline: mocked beam training-report status and three TDR integration fixtures with absent neuromodulatory reference. No masking, no rewriting those fixtures; not part of selected green contract. Existing integrated hippocampus assertion requiring last-tick recall was also baseline-invalid; repaired test observes actual recalls over whole theta cycle with per-tick score/ID alignment.
