# CAM Phase XX — joint exact-anchor native training, adaptive retrieval, compression

**Synthetic tiny native CPU integration study, not G3 acceptance.** No new
runtime owner or production rule introduced in this phase; exercise the
previously implemented scopes together. In particular no default change,
external decoder or main mutation.

## A. Integrated study

Reproduce the exact old TRAIN wave and Phase XVI dual multiscale
temporal representation update with Phase XV joint protected paced
projector credit on actual two-repeat training (136 declared targets
per seed). Three deterministic seeds 17/31/53. The original source
checkpoint and training clocks are not reconstructed from weights.
Each arm begins from the same exact posttraining native state,
with independent native read-only quiet-settling transaction.
Use Phase XVIII predictive factors: old observed TRAIN vectors
protected, new TRAIN output subspace fit, DEV-only smallest admitted
residual rank (threshold .10). In case of DEV rejection, factor
arms fall back to dense explicitly, no reserve-informed selection.
The Phase XVII adaptive read coefficients are loaded from the exact
previous synthetic TRAIN/DEV calibration artefact, SHA256
`04f65d23d3235eb8367086dbb205121177dd6bc0df7708fdab3a238db2d86915`.
No refit or adjustments based on the integrated receiver's held-out
observations.

Actual 2×2 controlled native evaluation:
- dense_nominal: native dense projection and nominal CA3 recurrence;
- dense_adaptive: Phase XVII target-blind read selection, dense;
- factor_nominal: predictive protected factor projection, nominal read;
- factor_adaptive: both exact native read-only scopes simultaneously.

Native forward scores not replaced by teacher or target. The
adaptive rule computes a bounded extra detached trajectory, and the
factor scope retains dense weights and computes diagnostic dense
comparison. No actual memory release, speed or global-energy claims.
Factor/CA3 call receipts, exact owner/clock restoration and source
identity remain explicit. Compare old TRAIN and prior model-unseen
reserve cases, and four new marker combinations absent from previous
training or probe prompts. Actual independent free rollouts,
reference-prefix exact native conditional raw dot and paired EOS
signs remain separate. No G3 or larger corpus.

## B. Resident SWR preflight rather than unsafe activation

Phase XIX demonstrated chronology-aware native sequence consolidation
in isolated attested episode banks. To integrate it into the tiny
trained Flat, audit the **actual resident** episodic bank before sleep:
count valid attestation records, strict adjacency and native/candidate
expected eligible transitions without drawing RNG, modifying bank,
writing sequence weights or producing fake chronology. The ordering
of independent language episodes in a buffer is not admissible
trajectory evidence. A missing provenance row cannot be converted to
an attested edge merely because a training receipt exists. No new
sleep or SWR call is made in this joint read-only evaluation.

This distinguishes an implemented mechanism, an individually tested
native owner path, and admission on a real combined receiver.
Any further actual integration of SWR requires explicitly supplied
trajectory source/provenance, exact current physical query/store
receipts and separate physical/resource/retention verification.

```sh
python -m tools.probes.cam_native_phase20 --seeds 17 31 53 --out phase20.json
python -m tools.probes.cam_native_integration_audit phase20.json --out integrated-audit.json
```

## C. Native three-seed result

Source `9c6f18e6ffc1c57d4b844b16b3de57dfa6a4f4c3543c354364536226a6b324e9`
(exact Phase XIX runtime; only diagnostic tools added).
Actual training clocks 434/442/416, update counts 118/112/118.
All three DEV selections retained rank 4; old protected span ranks
45/30/23 as in Phase XVIII. Total native evaluation/calibration ticks
4,360 including 288 actual free cases and 720 conditional dot-exact
native distributions (600 eventful). Exact receiver restoration after
each native conditional, free evaluation and scope.

| Arm | Adaptive native reads | Factor calls | Individual exact free /72 | Correct free pairs /36 | Both-eventful conditional /36 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense nominal | 0 | 0 | 8 | 0 | 31 |
| Dense adaptive | 880 | 0 | 8 | 0 | 31 |
| Factor nominal | 0 | 539 | 8 | 0 | 31 |
| Factor adaptive | 880 | 539 | 8 | 0 | 31 |

All 1,760 adaptive scoped reads independently rechecked:
every one selects the fixed fallback step 1 on this tiny receiver
(the positive adaptive deviations observed in isolated capacity
experiments do not occur here). 1,078 actual factor calls in total.
Factor and adaptive combined scopes both active, no silent fallback
to dense; selected rank admitted on DEV. Per-seed integrated relative
factor projection errors 1.26295%, 1.85772%, .52270%, identical
between nominal and adaptive factor arms. Factor packed reduction
42.58%, 60.16%, 68.36%, arithmetic only.

All three treatment arms reproduce dense nominal free output strings
and termination reasons **216/216 case comparisons**. All dense
positives preserved, old TRAIN 3/3, prior reserve 1/1 and new fresh
4/4; no extra gained responses. All 144 canonical conditional pairs
have zero correct opposite EOS signs (124 jointly eventful);
0/144 actual free pairs both correct, including 0/48 new fresh.
Thus composition compatibility and preservation of the observed
tiny free behavior are demonstrated, not improved native language.

### Resident chronology bottleneck

Each actual post-training native Flat has 32 stored Hippocampus
episodes, **0/32 explicitly attested chronology, 0 proven edges**,
three seeds (96 episodes). Offline native strict-provenance expected
events 4/blocked edges 3; candidate expected events 1/proven edges 0,
no actual replay executed. It would be scientifically invalid
to assign chronological links from storage order or inject synthetic
transitions between these independent prompt/answer pairs.
The next required mechanism is an **explicit source trajectory
manifest bound to real query-address observations and actual terminal
episode stores**, not reconstructing old missing chronology.

[Raw evidence](cam_phase20_native_integration_2026-12-28.json.gz),
decompressed SHA256 `43aa60efd34432d9446ba89550b36a8364544eafc9aabd0af28ab6db14d4be54`.
[Receipt audit](cam_phase20_native_integration_audit_2026-12-28.json).

## D. Validation

No runtime Python source change compared with XIX. Explicit default
cross-check: three inference seeds 27/33 raw, 33/33 under latency/
process-pointer projection, exact raw rollback/wake ticks; training
3/3 initial, cortex, SLL, RNG, clock, training metrics and native
free receipt agree, full raw posttraining hashes differ across
processes, exact within-owner restore. [Parity](cam_phase20_default_parity_2026-12-28.json).
Selected CPU contract + CAM **3,240 passed, 8 skipped, 15 subtests
passed** (255.80 s); separate NightLab/native-generation seam
**1,007 passed** (79.45 s), overlapping unique counts.
Compilation/diff check.

**Decision:** joint exact-anchor compatibility of these implemented
experimental mechanisms is demonstrated. Do not activate production
or merge; no language acceptance or G3. Proceed to explicit native
episode chronology provenance if time permits; no invented links.
