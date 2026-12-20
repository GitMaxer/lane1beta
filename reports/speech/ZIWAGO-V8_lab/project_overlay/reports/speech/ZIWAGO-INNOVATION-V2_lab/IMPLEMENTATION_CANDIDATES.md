# Implementation candidates — live research handoff

All candidates remain confined to the v2 disposable lab. No production source, checkpoint, dependency environment, or V1 marker has been changed.

## A. Diversity-aware event clock — reject as a speech/readiness fix; retain only as an efficiency baseline

**Code:** `lab/event_clock.py` (`Clock`, `extend`) and `lab/event_sketch.py` (`EventSketch`, `encode_many`). The clock uses only the current physical span and actual final-source/raster evidence; it does not inspect token IDs, target labels, vocabulary position, or logits. It has a hard 17-tick cap and a separate `quota_met` result.

**Evidence:** the offline fixed17 replay met K=2/D=3 in 170/192 spans and 26/48 first-token spans. The four-seed clock-matched free-run gave fixed17 1/16 exact and 6/16 first-correct, `two` 0/16 and 2/16, and `diverse` 0/16 and 0/16. This is a joint clock+matched-TRAIN-head comparison, not a pure fixed-W intervention. The separate held-out teacher crossover held the same fixed17 TRAIN W: across 61 common fresh positions `two` incurred 28 losses/2 gains, mean ΔNLL +0.31158 and Δrank +1.1967; across 62 `diverse` incurred 24 losses/4 gains, ΔNLL +0.22721 and Δrank +1.0323. NLL worsened in each of the four seeds. See `output/clock_fixed_w_teacher_comparison.json`.

**Decision:** do not integrate this K/D rule as a readiness or speech-quality mechanism. Its event quota is not a proxy for decoder-useful information; early return caused measurable readout degradation. Keep the bounded clock implementation only as a negatively validated lab baseline for future resource scheduling. Any successor must pass same-W held-out scoring and free-run checks before promotion.

## B. State-consistent shared projector — keep lab-only; current held-out evidence is negative

**Code:** `lab/fit_state_vi2.py`; fitted candidates are in `output/fits/state-consistency-seed20264000.json` and `...seed20264001.json`. It fits one SLL projector to matched state0/4/12 features, with a train-only gamma penalty on paired logit differences. No new decoder or vocabulary is introduced.

**Evidence:** seed 20264000 selected λ=.1, γ=1 from grouped TRAIN CV; seed 20264001 selected λ=.1, γ=0. An independent offline feature×W rescore (`output/corrected_state_capture_rescore.json`) confirms the earlier held-out projector values: seed0's state0 head scored 12/15 at states 0 and 4 and 13/15 at state12; its state-consistent head scored 10/15, 10/15, 11/15. Seed1's state0 head scored 9/15, 8/15, 8/15; the pooled γ=0 head scored 5/15, 7/15, 6/15. It does not consistently improve the state0 W, and no paired free-run generation has used these state-fitted heads.

**Decision:** do not integrate or call it stable yet. Candidate code and weights are reproducible; require a new locked free-run comparison against state0 W on at least two fresh seeds, with no gamma selection from dev/blind.

## C. Separate raster and structured-memory views — do not fuse or add a second voice

**Code:** the single-SLL hooks in `lab/route_innovation.py`, plus `lab/structured_memory.py`. `raster`, `memory_only`, and temporal event views replace the SLL feature vector while keeping the same decoder. They do not add logits.

**Evidence:** in 32 same-prompt raster/memory factor pairs, physical first-token frame hashes matched exactly. Correct-first-token outcomes tied in 28/32 pairs; each view won one pair per query. Exact free sequences favored raster only slightly (ordered_only 1 vs 0; ordered_residual 2 vs 1). The total exact outcome remains sparse and seed-dependent.

**Decision:** retain these as competing single-input representations. Do not combine feature vectors or scores until a train-only candidate has a replicated held-out benefit and a matched free-run test.

**Archive audit:** across six S025 fixed-physics configurations, count and span each scored 32/96 held-out positions (mean NLL 1.64 and 1.70); memory-only scored 26/96 (1.71), continuous memory 26/96 (1.73). On the reserved split, count scored 38/96 and memory-only 29/96. A separate 40-sequence permutation audit found bag/count features completely insensitive to order, while bound/mixed features changed (mean distances 0.930/0.598). Any future memory representation must preserve ordered event identity, but the current temporal-memory candidate has not earned promotion by held-out speech metrics.

Paired correctness confirms the direction without relying only on aggregate totals: among the 96 held-out targets, memory-only alone was correct on 7 and count alone on 13 (76 ties); on 96 reserved targets the comparison was 7 vs 16 (73 ties). This small archive is not a statistical guarantee, but it gives no basis to replace the current event feature with memory-only.

## D. Physiological readiness gate — no accepted threshold yet

**Code candidate:** derive a passive readiness record from actual per-span `source`, zonal spikes, refractory and membrane/energy telemetry. `output/analyze_v2_state_readiness.py` and `output/analyze_free_readiness.py` are reproducible offline readers. A future gate may request more real dwell within the existing cap; it must not alter physiology, create spikes, or alter logits.

**Evidence:** the complete four-seed free-run matrix yields 1/16 exact at state 0, 1/16 at state 4, and 3/16 at state 12; first-token correctness remains 6/16 at every duration. State-12 exact gains appear in seeds 20264000 and 20264002 only. Corrected held-out teacher rescoring through the same state-0 TRAIN W covers 62 paired fresh positions: state 4 is 35/62→34/62, 3 gains/4 losses, mean ΔNLL +0.00332; state 12 is 35/62→38/62, 5 gains/2 losses, mean ΔNLL −0.01176. Per-seed directions still differ: state 12 helps seeds 20264000/02, loses one net correct item in 20264001, and leaves 20264003 accuracy unchanged with slightly worse NLL. Earlier comparison JSON decision fields are invalid: they read zeroed fixture-projector logits instead of the locked W. Coupled state history has a modest average effect, mainly on continuations, but no first-token recovery or per-seed guarantee. A universal wait duration, ATP threshold, or event-count-only gate is not justified.

**Decision:** candidate is an observation contract, not an accepted control policy. The state treatment advances several live carriers while learned weights remain fixed: `u_syn` recovers/spends (`ziwago/core/synapse.py:890-934`), astrocyte Ca updates synaptic `stp_gain` and dendritic `theta_ca` (`ziwago/cortex/column.py:843-847`), and integrated 2-AG eject can lower recurrent `u_syn` (`ziwago/organism/integrated.py:979,1280-1307`; `column.py:627-630`). The actual per-path magnitudes are absent from V2 traces. Before a wait policy, extend a disposable lab capture with these values and test one-carrier-at-a-time branch interventions from identical runtime snapshots. Do not infer a transmitter effect or implement a production gate. Separately test constructor variance with matched MoE/VSA memory-only and SLL-native-span axes after resource admission.

**Chemistry snapshot addendum (2026-12-10):** 14 existing completed captures show small ACh/adenosine/ATP-lactate drift under 0/4/12 zero-sensory ticks, while tonic DA, NE, 5HT and most receptor/gain fields are essentially unchanged. Since the treatment advances multiple coupled dynamic states, this does not justify a transmitter-specific readiness policy. Keep the proposed mechanism telemetry-only until a cause-isolating experiment and replicated free-run benefit exist.

**Clock crossover addendum (2026-12-10):** the four-seed K=2/D=3 clock experiment is now complete. The same fixed17 W loses held-out target quality under both shortened acquisition policies, and clock-matched heads also fail to recover free speech. This rejects the current threshold as a stable readiness policy. A successor must measure decoder-independent useful information rather than event count alone and preserve enough dwell for the actual feature path.

The empty-output mode is not just imposed by the experiment: the pinned production `SpikingLanguageLoop` zeroes features without a final zonal Mesh event, and `Flat` stops with `no_mesh_event` rather than selecting from all-zero logits (`spiking_language.py:172-223`; `flat.py:4330-4337`). This is a genuine production event-availability condition for stable speech, while the seed-0 verb correction shows it is not the only failure mode.

`SLL.learn()` likewise returns eventless before applying token/readout or token-to-Mesh credit (`spiking_language.py:309-323`), although the preceding `life.present()` may still perform other local cortical updates. This is a plausible bootstrap gap, not proof that all learning stops. Preserve the zero-logit safety check; a future candidate should explain how real informative events become available on supervised prefixes and be evaluated with train/runtime route parity.

## E. Event Ledger / local W adaptation — gate not met

**Code available:** `lab/event_ledger.py`, `lab/adapt_vi.py`, `lab/ledger_audit.py`, and `lab/audit_ledger_archive.py`.

**Archive evidence:** six S025 fixed-count archive configurations show online-only training raised new-family train accuracy 63/192→72/192, held-out 28/96→29/96, and left reserved at 34/96. Replay variants raised held-out to 30/96 but reduced reserved to 33/96; the old split also lost one correct item in replay arms. This audit used no fresh physical forward or free generation.

**Decision:** do not run ledger learning now. The frozen factor/state evidence has not produced replicated, stable free speech, and the archive-only adaptation gains are small and trade off against reserved retention. Adaptation would confound input state, representation, and decoder. If a later frozen candidate replicates, use a separate disposable W-only ledger with an observed target, unique event/frame/version IDs, bounded update, rollback, and frozen baseline; never train on the model's own argmax.

**Best bounded-plasticity code to retain for that later gate:** `lab/local_plasticity.py` fits a train-only `within` metric, projects the CE direction through it, and limits update/path and per-example logit shift; `lab/margin_guard.py` additionally clips against frozen old-example margins and verifies rounded weights. In the archived count-feature training summary, `within:4` maintained old correctness at 73/96 versus 72/96 before and raised new-family training correctness 63/192→96/192 with no old losses. However its matched held-out/reserved scores were 30/96 and 31/96 versus frozen count 32/96 and 38/96. On span features, warm-within scored 31/96 held-out and 32/96 reserved (frozen: 32/96 and 32/96), with lower mean NLL 1.58/1.57 versus 1.70/1.68. This is a useful local candidate with a representation-dependent tradeoff, not a proven speech improvement; all results are archived feature replay, not live SLL/Mesh learning or free generation.

## F. Constructor-axis interventions — complete; effects are mixed and non-promotable

The reciprocal MoE/VSA axes on seeds 20264000/01 and native-span SLL axis are complete, with matched TRAIN heads and free runs. No component swap produced replicated quality gains. MoE changed cortical/topology hashes; VSA kept cortical/topology and W/E/T/Z/R hashes stable; SLL changed E/T only. SLL grouped-CV gains/losses reversed across seeds, and free-run exact/first scores were unchanged. Do not infer that all initialization or SLL features are irrelevant; this protocol establishes only that these donor-seed constructor interventions do not currently rescue speech. The protected path and hash evidence are retained in slots 53–66.

**Native-route pre-screen:** the same λ=.001 `span` heads fit from factor TRAIN traces yielded 12/15 and 3/15 on already captured state0 dev for seeds 20264000/01, with all six classes supported. This between-seed contrast is confounded by MoE/VSA and is not evidence that SLL initialization causes the difference; it motivates the matched `span`-only seed swap. The output is teacher-forced and not free generation.

**Protocol interpretation:** `lab/fixture_vi2.py` saves/restores Python, NumPy and Torch RNG around each component constructor. The MoE and VSA axes use the donor seed; other modules use the recipient seed. The SLL axis uses donor+19, matching its normal seed offset. Each one-axis variant gets its own matched train capture and W, then a free run with the same override. Treat this as a constructor-initialization intervention, not transplant of hidden runtime state. A MoE-axis change also changes topology/mesh, so check the recorded topology and tensor hashes before attributing an effect to initialization alone. The meaningful SLL-axis extension uses native `span`, not the bypassed `memory_only` representation.

## G. Exact sparse execution — lab implementation candidate, not yet a production speedup

**Code:** `lab/sparse_compute.py` contains a source-hash-guarded `FrozenSparseRoute` for the pinned disposable mesh; it preserves global eligibility decay on silent ticks, checks graph storage/version, blocks learning while installed, and falls back to native code outside the frozen CPU contract. `lab/event_sketch.py` computes multiple ordered event features in one pass. Neither is installed in production.

**Evidence:** the bundled S019 archive audit reported 55,296 dense zonal edge slots versus 6,912 active slots, with zero source mismatches and exact activity/projection/trace parity. The S025 archive audit measured 2,634→1,264 E-pool row operations; direct gather differed by at most 2.86e-6 and caused 0/960 argmax changes. Batched event sketches reduced repeated pushes 21,072→2,634. A NumPy 8-zone×2048-population microbench gave about 9.2× speedup at zero density and 3.2× at 15%, but sparse was about 1.06× slower at full density; the current 2-zone×32 fixture has no consistent timing win. Packed full frame logs improved size by only about 0.4%.

**Decision:** preserve the candidate, but do not merge it or claim production speed/quality benefit. The next implementation experiment should compare native versus sparse on the real Torch CPU mesh with identical input/state, source hash, event traces and outputs; select the path from measured density only if the crossover is reproducible. Dense/high-density fallback is required. Do not skip physical ticks, recurrence, chemistry or eligibility decay.

## H. State/RNG alignment control — diagnostic implementation only

**Code:** `output/IMPLEMENTATION/state_rng_control_vi2.py` derives a stable per-sequence seed and temporarily wraps the disposable V2 route. It logs fingerprints for Python, NumPy, Torch CPU, core-Python and temporal RNG. The job's base seed remains the standard state-conditioning seed; only downstream continuation is re-aligned. `state_rng_runtime/` dispatches through the existing protected launcher, Job Object limiter, source pins and immutable markers. Three pure/mock tests pass; the full protected path completed on two seeds.

**Evidence:** each seed used one locked train-only W for paired 0/12 state branches; query and native preparation matched and the before/after downstream RNG fingerprints were equal. Four of eight generated strings changed, but both arms remained 0/8 exact and 2/8 first-token correct, with 8/8 fresh first events. The experiment demonstrates state sensitivity, not useful generation or a single physiological cause.

**Decision:** keep this wrapper as a lab diagnostic for future carrier-isolation experiments. Do not copy it into production as an RNG reset or readiness policy. Its call-boundary seeding is part of the experimental control and must not silently change live randomness.

## I. Temporal prefix candidates — do not integrate

`output/IMPLEMENTATION/rescore_rng_derived_vi2.py` is a narrowly scoped audit derivative for slot 241 only; the manifest records the pinned rescorer SHA and the single modified assertion. Standard jobs continue to use the standard rescorer. Do not generalize this one-off seed contract.

The prefix-mean and fixed-17-bin candidates use the same SLL head shape and full vocabulary, but did not improve grouped TRAIN CV, and complete class support existed in only 2/4 seed folds. The full-span baseline won accuracy. The relative-bin prefix probe can reassign historical events as the prefix grows. Do not integrate early-stop or append-stable transforms on this evidence.

## Next implementation decision

1. Keep physiological readiness as telemetry-only; no universal wait, ATP, chemistry or event-count gate.
2. Before any local plasticity or Event Ledger, close the upstream event-to-readout information gap with read-only carrier telemetry and an explicitly preregistered single-carrier intervention.
3. Keep the existing single decoder and safety behavior. Do not add logits, vocabulary masks, n-grams, or self-label updates.
4. Promotion requires same-state/train-only provenance, event and feature hashes, a held-out gain, replicated first-token/free-sequence benefit on at least two fresh seeds, and preservation of old/reserved performance.
