# Round 04 — jointly consistent hippocampal chronology before strict CA3 replay

Baseline `e4b13d360aeb69d0c83f054b182e822b115424d3`. Independent CPU PyTorch 2.6.0+cpu, Python 3.12; 27 Dec 2026 07:00–07:06 EET. This is a verified **explicit strict-mode candidate**, not a change to default legacy replay, trainer, organism weights/checkpoint, or G3. [Machine-readable evidence](round-04-memory-evidence.json).

## Falsified hypothesis: locally matching receipts suffice to prove an exact lineage

Three individually well-formed observations are admitted by the actual public `Hippocampus.store_episode` path in a tiny EC16/DG48/CA3-64 native fixture. All have identical source SHA and trajectory name:

| Step | Tick | Attested previous tick |
|---|---:|---:|
| 0 | 12 | — |
| 1 | 17 | 12 |
| 2 | 17 | 13 |

Step 1 is claimed at both tick 17 and tick 13 (by step 2's predecessor attestation); distinct actual steps also share tick 17. There is no jointly valid strictly increasing integer timeline. Nevertheless baseline native `swr_replay(direction='forward', transition_policy='provenance_only')` selected `[0,1,2]`, reported eligible2/accepted1/skipped1, and wrote exactly one CA3 sequence coefficient `w_ca3_seq[1,0]=0.029999999329447746`. Baseline read-only expectation and chronological candidate each reported one attested pair; DHT graph diagnostic called 1 forward+1 reverse directed edge consistent. This is a reproducible false-positive *provenance label*, not a claim that the first two actual physical observations themselves were fabricated.

Fresh independent cases: a gap with impossible tick spacing, a locally adjacent pair with impossible origin (steps2,3 at ticks1,2), and a valid second source with the same trajectory name and overlapping ticks. Native accepted counts reproduced by baseline then candidate (forward; reverse/auto also tested):

| Receipt bank | Strict CA3 accepted, baseline→candidate | Default legacy accepted (unchanged) |
|---|---:|---:|
| Same physical tick / conflicting predecessor | 1→0 | 2 |
| Impossible sparse interval | 1→0 | 2 |
| Impossible zero-based origin | 1→0 | 1 |
| Equally named independent valid source amid conflict | 2→1 | 4 |
| Sparse but consistent evidence with missing steps | 1→1 | 2 |

All default-legacy state hashes, replay IDs, callbacks, and CA3 receipts are byte-identical across these five cases and three directions. Evidence contains exact synthetic fixture state digests, no private data.

## Minimal candidate and mathematical scope

For each `(source_sha256, trajectory_id)` namespace, every admitted chronology record contributes the constraint `(step,tick)` and, at nonzero step, `(step-1,previous_tick)`. A complete physical chronology with strictly increasing nonnegative integer ticks can exist iff each constrained step has exactly one assigned tick, and sorted constrained steps satisfy:

- `t_first >= s_first` (there must be room for steps 0 through s_first−1),
- `t_next - t_prev >= s_next - s_prev` for every successive constrained pair.

Necessity follows because each actual step consumes at least one tick. Sufficiency follows constructively by placing the missing prefix immediately before the first constrained tick and missing interior ticks immediately after the previous constrained tick; the spacing inequality guarantees room before the next constraint. **This proves consistency, not observation**: no missing event is synthesized or labeled as a valid learning transition. Unique actual endpoint IDs, adjacent observed steps and exact `previous_tick` match are still required by the existing predicate. Duplicate identical observed steps remain ambiguous locally via the unchanged owner-count check.

Common `_chronology_conflicts` scans the resident attestations. It does not choose a favored receipt when two constraints conflict. Only explicit `provenance_only` CA3 transition credit quarantines a jointly impossible namespace; independent namespaces and unaffected valid receipts retain ordinary behavior. This is deliberately conservative: a locally correct pair in a contradictory lineage is withheld because the exact source's joint witness is not established. Correct upstream receipts rather than weakening the guard. Do not treat this as a lifetime ledger: evicted records and missing/malformed observations do not establish completeness. The production/default `legacy` policy never builds the conflict map. Existing individually valid `store_episode` admission remains permissive, so partial historical capture can still be stored for inspection.

`audit_swr_provenance_expectation`, `audit_chronological_replay_candidate`, and `audit_dht_transition_provenance` now use the same predicate. Offline diagnostics add conflict-category counts only when the resident evidence is contradictory; ordinary reports are byte-identical. DHT edges themselves are unchanged and ambiguous graph endpoints are reported as such, not relabeled as causal. Native RNG, selection order, attenuation, cortical/language callbacks, and default learning rules are unchanged. Strict gating covers SWR **CA3 transition writes only**, not permission to suppress all replay or alter REM bridges. A combined sleep with REM may still write associative CA3 coefficients through its independent existing mechanism. Current native default caller does not opt into provenance-only; no claim of improved language generation, retention, or G3 behavior.

## Independent validation and limits

- 12 new public-fixture regression/control cases on unmodified baseline: **9 failed, 3 passed**; failures assert the actual native accepted count or produced weights before diagnostic output checks. Candidate all 12 pass. Additional finite-domain exact oracle enumerates complete increasing integer timelines rather than using the gap inequalities: **2,997** cases (2,485 exhaustive pairs from 70 possible well-formed small receipts, 512 deterministic mixed triples/quads/quintuples), 220 feasible / 2,777 infeasible, zero mismatches; reversing every input order preserves conflict classes. This validates the stated small integer constraint model, not semantic truth of caller-provided observations.
- Targeted suite new + Wave12/34/35/36/40: **113 passed, 0 failures** (3.22s). Broad CPU memory/CA3/role/replay and sleep suite **660 passed, 1 CUDA-dependent skip**, 29.54s. Excluded two independently previously reproduced baseline failures `test_memory_localization.py`, `test_scalable_scene_replay.py`. No new full-suite or GPU claim.
- Paired raw ordinary public-path parity: **94/94** JSON state/receipt comparisons byte-identical on exact baseline and candidate: 24×2 Dual.tick FP32/CPU BF16 autocast, 8 stores, 24 actual SWR calls across all directions/both policies, 7 diagnostics, 4 sleep cycles, 3 contradictory banks deliberately run under default legacy. Combined digest `efe432c348e7149f20f1a63dd5c2e0004f96568faa551b21cbdaa85e9fdbddb0`. No projected/skipped state fields.
- Optional metadata-validation cost: O(S log S) sort, S at most 2N observed/inferred constraints; no tensor or accelerator synchronization added to ordinary/default replay. Actual replay-buffer cap512; isolated complete 512-record metadata helper median **0.397 ms** (9 repeats×25 calls, one torch thread, range .321–.803 ms under contention). Artificial 128-row .077ms and 4096-row 16.23ms noisy, not GPU or whole organism measurements. No runtime acceleration claim.

Disposition: verified candidate for explicit strict provenance policy and read-only audits; **E5 / I3 / C1 / R1 = 13**. Impact is scientific integrity of replay admissibility, modest current default operational impact because legacy remains default. Risk of conservative false negative under contradictory source metadata is explicit and intentionally preferable to false proof. Exact G3 evidence is still required before broad training policy change.

Separate observed follow-up (not patched here): actual baseline `store_episode` accepted `target_ids=[torch.tensor(True)]` and `cortical_traces={torch.tensor(True): ...}` as integer token and zone 1; rank-one one-element integer tensor was also accepted. NumPy bool was rejected in this environment. This concerns exact discrete ownership independent of chronology; keep for separate admission audit. No arbitrary callback rollback or future ledger inferred from this round.
