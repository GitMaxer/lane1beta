# Wave33 memory integrity and experiment boundaries

Base: `2f5e76a`. CPU PyTorch 2.16.0+cpu, two OMP/MKL threads. No G3, GPU, checkpoints, data or native learning policy were modified.

## Reproduced defects on the base

| Actual owner/entry point | Baseline witness | Narrow repair |
|---|---|---|
| `SBCVSAShardedHippocampus.route_contextual_replay` | A six-episode native DHT did 48 + 48 inspected records for the same query/budget, but receipt reported 48. Five ranked IDs were reported as replayed although count=2 and gamma advanced 10 ticks. | Share the same retrieval result with PPR (only its original top three), report `ranked_replay_candidates` separately and `replayed_episode_sequence` as exactly the executed prefix. |
| DHT graph insertion and retrieval | `link_episodes(0,999,weight=9999)` creates a ghost episode, even though no address or stored content exists. PPR can rank it as a replay candidate. | Reject new edges with missing IDs/nonfinite edge weights; filter orphan IDs from legacy seeds, neighbors and bucket results without silently claiming those stale records were not inspected. New stores skip stale existing link endpoints. |
| `DualHippocampus.verify` | The direct lookup and PPR fallback use the same selected buckets when the adaptive probe count matches the PPR fixed mismatch 0.35. | In this case only, share the first result; otherwise keep both independent searches. Closed gate still does not query. |
| `Hippocampus.rem_recombine` | Legacy rank-one EC/DG/CA3 records: raises `outer: Expected 1-D argument self, but got 0-D` after state hash changes from partial semantic writes. | Preflight the finite, compatible EC/CA3 populations and scalar metadata before aging or any semantic writes. Legacy single-sample CA3 vector is consumed as the same batch-one representation as SWR. |
| `Hippocampus.step` / `DualHippocampus.tick` | NaN adenosine maps to 1.0, increments tick and modifies state. | Reject nonfinite waking modulatory values before either owner advances. Existing finite clipping and dynamics stay unchanged. |
| `ThetaClock.configure` | NaN cycle steps accepted, next phase is NaN, gate reports encoding. | Validate frequency, dt and configured steps before assigning mode or resetting state. |
| `MergedLaplaceBank` / `LaplaceBank` | FP16 then FP32 reset leaves decay alpha up to 0.0001726747 away from original FP32 values. | Recompute decay from the stored configured taus on dtype change, preserving same-dtype restored alpha. Reject integer state dtype before reset. |
| `SilentWorkingMemory.write/probe/tick` standalone | Negative threshold and empty cue produced four active units; one-coordinate write broadcasts across entire population; invalid scalar/pattern not rejected. | Validate write dimensions/finite input and never count exactly zero response as activity. Passive tick skips unused matrix-column reduction. |

Tests: the first broad suite passed 176 with one skip; final follow-up suite including the new same-probe-budget verifier regression and integrated hippocampal entry points passed 128. Test counts overlap. No GPU acceleration measured.

CPU alternating baseline/patched benchmark on an actual 512-episode DHT (12 matched pairs, first two warmup): median route 113.579 → 45.241 ms, **2.51×**. Full runtime state SHA and report SHA agreed in all pairs after explicitly mapping the old mislabeled sequence field to the new ranked-candidates field; the actual replayed-prefix relation is separately asserted. This is operation-level, under concurrent CPU work, not an end-to-end organism or GPU speedup.

The DHT ranked candidates field is an associative ranked list, not proof of temporal causal order. The new replay count matches actual selected addresses and physical gamma/Theta accounting; unbind fidelity remains address integrity, not retrieval correctness.

## Research proposal: measure exact-organism pattern separation/completion independently

A DHT address samples B=16 coordinates from each population of width N:

```
indices(b,s) = (17*b + 13*s) mod N
```

This map depends only on the sampled coordinates. Every perturbation supported outside that set leaves that shard's address **exactly** unchanged, before quantization. It has at least N-|indices| input directions of blind space and potentially many more quantization aliases. This is a geometric property of the existing address operator, not evidence that G3 has failed. More shards or unbind fidelity do not prove semantic distinction, and rehashing all slots would change their identity, invalidating transfer contracts. Do not silently change this mechanism.

Recommended external experiment on a protected exact-organism trace set:

1. Group positives by observed physical trajectory and semantic family. Separate genuine aliases (same target) from hard negatives (same DHT address, different targets, or SDR alias pair). Split train/dev/reserve by family/trajectory; same seed/state, never another organism.
2. Compare native DG support overlap, EC cosine, native uncalibrated CA3 score and final cleanup score against matched query/target identity. Log address-bucket recall, positive ranks, distractor false-admit rate, true-abstention, and conditional completion. Do not conflate CA3 cleanup score with raw gate.
3. For each native trace, vary only an observed cue component under reversible evaluation: partial cue, observed same-role distractor, different-role distractor, missing versus inactive zone. Report separation between *observed* different memories vs reconstruction of same memory; require exact rollback and same source identity.
4. Quantify loss of distinction as the count of distinct target families per address, collision-pair rate, and worst-family false admission; bootstrapped intervals at family level. Sweep memory size and retrieval noise. Native free generation/retention remains decisive.
5. If a weakness is empirically confirmed, evaluate an external residual retrieval index or supervised projection as a candidate in isolation. Keep existing native slot basis/hash unchanged until an independently validated reintegration gate passes. Report disambiguation by information actually present, never inference answer bans or token injection.

Relevant primary experimental/theoretical evidence: Neunuebel & Knierim (2014), [CA3 retrieves coherent representations from degraded input](https://pmc.ncbi.nlm.nih.gov/articles/PMC3904133/), shows separation/completion can be operationalized against independently observed reference patterns. Ahmad & Hawkins (2016), [How do neurons operate on sparse distributed representations?](https://arxiv.org/abs/1601.00720), derives sparse recognition/interference scaling; it supports measuring collision and false-match rates at actual memory load, not assuming independent uniformly random SDRs or biological equivalence.

Deferred: CA3 raw admission versus cleanup threshold semantics, physical vs token snapshot TTL, PPR temporal association versus proven causal transitions. These require explicit scientific contract and exact-organism evidence, not speculative changes to native rule.

## Supplemental matched baseline evidence

A complete-state/report SHA comparison on the same fixtures through the real public methods (baseline functions from `git show 2f5e76a`) subsequently passed:

- `DualHippocampus.verify`: 512 same-code stored episodes, equivalent probe budget, 12/12 pairs; CPU median 161.480 → 33.909 ms (**4.76×**). Concurrent workload timings are noisy; the deterministic observation is that two identical searches become one, not a four-fold reduction in the theoretical operation count.
- `DualHippocampus.tick`: 20 native waking steps, alternating enabled/disabled learning; every output SHA and final full state SHA identical.
- `Hippocampus.rem_recombine`: 32 valid stored episodes, 12/12 complete report/state SHA pairs, CPU median 11.697 → 8.594 ms (1.36× under concurrent workload; no speedup claimed beyond this fixture).
- Actual `vector_to_block_code` adversarial blind-space witness: for widths EC=32, DG=96, CA3=64, context=32, all four sample exactly 16 coordinates. Binary unit differences in every omitted coordinate (16,80,48,16 coordinates respectively; L2 norms 4.0,8.94427,6.92820,4.0) left each corresponding code **exactly equal**, as predicted. This is a synthetic geometric counterexample, not a G3 measured collision rate.
