# CAM XCII — native same-query counterfactual source delivery and theta opportunity

## Why this direction

LXXXVI showed that an authenticated eligible bucket can increase actual native graph/consumer access, not correct free answers. LXXXIII localized an actual post-training head/feature failure and premature EOS. XCI recommended a more discriminating opposite-world endpoint rather than another local memory or loss tweak. Inspired by [CounterMem (EMNLP 2026)](https://aclanthology.org/2026.findings-emnlp.1054/) (counterfactual memory-use evaluation), [FaithEval](https://arxiv.org/abs/2410.03727) (inconsistent/unanswerable/counterfactual contexts), and [MIRAGE](https://aclanthology.org/2024.emnlp-main.347/) (answer attribution from model internals). These are external LLM research ideas; no external model, decoder, synthetic language logits, or reproduction of those methods in native Flat.

The experimental receiver is the exact final research runtime from LXXXVIII, package SHA bc8cc24979fdff2a529f8b10ef84658af26d66242ec3dfb86dbda71fc909014f; phase/source pin d89935296f322d0ec5d224cd1da6941c4bd4abbd. No runtime source file modified. Main pin 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f. This phase implements an executable read-only native experiment and independent audit contract, not production automatic query scheduling.

## Mechanism and experiment

For each of two synthetic fact keys, train four ordinary native one-token responses at actual terminal episode stores, with explicit version source presentation words; two different values valid on half-open intervals [0,10), [10,20), and two contradictory independent values on [20,30). Knowledge cutoff acquired at the native terminal tick, not declared retrospectively. Test identical encoded query text across five worlds A/B/conflict/unknown/future. The query contains neither context clock nor desired token; its text is held exactly constant across worlds and excluded from the training presentations. Only the metadata scope changes; accepted output is used by the existing free evaluator, not passed to native generation. Nonknown rows use an explicitly non-semantic scoring sentinel; absence of a vote or empty/EOS is NOT evidence of a true abstention policy.

At fixed native state, compare three modes: ordinary unscoped, strict bitemporal native admission, and existing LXXXVI scope expanding actual eligible primary bucket addresses. No hand-picked scores or decoder token masks. Each run uses ordinary native full-vocabulary raw argmax, exact physical delivery receipts; observed distribution wrapper only records actual detached logits, query SHA, source comparisons, TDR and mesh input context, and theta pre/post state. Full rollback of normalized owner, actual initial state and clock asserted. Unscoped result must be exactly invariant across all worlds even when the scoring reference changes.

### Native clock insight

The native token-mode theta gate is `retrieval_allowed() = (sin(2π*(token_index mod cycle_steps)/cycle_steps) <= 0) AND NOT retrieved_in_cycle`, using the actual floating-point state. A physical tick with `token_event=False` does not advance this token clock. The gate can legitimately prevent any DHT query, independently of source eligibility. It cannot be bypassed without violating the physical contract.

On diagnostic seed967, initial two-token prompt and longer five-token form both reached the first decoder with theta token index34 and then35 (positive theta); 8 actual zero-sensory quiet ticks kept token clock unchanged. Across 2 keys x5 worlds x3 modes x2 lengths x2 settling regimes =120 actual rollouts, zero first fresh event, zero scoped direct retrieval and expansions. This motivates an explicitly matched physical presentation experiment, not a phase-reset or EOS rule.

Locked final design (after pilot only; fresh seeds971,977,983):
- immediate: no preparatory ticks;
- cue_hold4: 4 actual native Life ticks carrying the *same actual encoded query vector* with token_event=False;
- cue_events4: 4 actual native Life ticks carrying the same vector with declared real repeated query presentations token_event=True.
These are different explicit experimental semantics at the same extra physical exposure; not claiming that adding artificial token events is equivalent to ordinary deployment. No learned owner update during strict evaluation; no forced gate, no synthetic clock increments, no target. Each actual presentation has its own observed physical tick, token index before/after, query hash, theta receipt and native recall IDs. Held/event schedules have identical actual stimulus hashes and physical tick IDs. Actual credit/event windows of the subsequent free generation may differ; report rather than equalize them.

Primary endpoint: both correct distinct answers including learned EOS on A/B (**6** pairs across 3 fresh seeds per regime/arm: 2 keys ×3 seeds; 12 individual known rows). Also verify first native event, actual PPR/direct admissions, positive first consumer source, real mesh episodic context, free completion including raw EOS. For 18 nonknown rows per regime/arm verify no positive scoped source; no explicit model abstention token trained. All tests are in a tiny public synthetic fixture, not semantic integration or G3. Generic extra-probe budget-matched control was not attempted because no qualifying both-correct baseline was established; raw record counts are retained, and access gain cannot be promoted as speed/accuracy.

## Pilot and fresh results

Seed967 pilot third panel (not included in fresh counts): 8 actual terminal stores/48 learning ticks. Immediate first events0/10 per arm. Physical cue hold and genuine presentations each10/10 first events; held direct calls0, events52 for each scoped treatment. In cue_events4 actual first positive eligible source native1/4 known vs expansion4/4; no unknown/conflict/future positive scoped source. All ten first decisions EOS in each warmed arm; both-correct0/2. Pilot2 is exploratory, third panel locked for fresh seeds.

Fresh 3 seeds, 24 actual terminal stores, 144 actual training ticks, 270 actual free rollouts, 1800 total evaluation/presentation ticks. All 270 first decisions were eventful; all 270 were immediate learned EOS. Every A/B prompt and first decoder query SHA matched within each arm (6/6).

| Regime / arm | First event /30 | Known first positive /12 | Both sources /6 | Changed logits A/B /6 | Correct+EOS /12 | Both correct /6 | Nonknown positive /18 | Direct calls / inspected | EOS−target mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate/unscoped | 30 | 0 | 0 | 0 | 0 | 0 | 0 | not scoped | 2.15557 |
| immediate/native | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 2.15557 |
| immediate/expand | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 2.15557 |
| cue_hold4/unscoped | 30 | 0 | 0 | 0 | 0 | 0 | 0 | not scoped | 2.16756 |
| cue_hold4/native | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 2.16756 |
| cue_hold4/expand | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 2.16756 |
| cue_events4/unscoped | 30 | 12 | 6 | 0 | 0 | 0 | 18 | not scoped | 2.13992 |
| cue_events4/native | 30 | 2 | 1 | 1 | 0 | 0 | 0 | 156 / 2590 | 2.15906 |
| cue_events4/expand | 30 | 12 | 6 | 6 | 0 | 0 | 0 | 156 / 2646 | 2.13469 |

The key comparison is **cue_events4/native vs cue_events4/expand**. Same 156 actual direct scoped calls; inspected 2590→2646 (+2.16%), 35 added bucket addresses, known first positive 2→12/12 and actual nonzero episodic context/TDR Pool C selection2→12/12. Both worlds' eligible source received positive votes in 1→6/6 pairs. No nonknown positive in either; unscoped event arm had 18/18 positive nonknown rows (not a valid truth source). First full-vocabulary logits differ on 6/6 same-query opposite-world pairs under expansion (vs1/6 native), yet winner remains EOS in every case. EOS-minus-canonical-first-token gap computed only offline from observed first raw logits and native reference receipt: mean2.15906→2.13469, all12/12 gaps positive in both. Mean target rank9.75→10.08 (1 best), not improved. No actual output correctness; no automatic promotion. Hold4 matched physical exposure activates neither scope retrieval nor memory context in this panel; actual repeated token events open the native theta opportunity. This does not isolate a unique causal internal subchannel because physical presentations also evolve native state. All source/clock/rollout contracts independently audited.

Raw SHA256 62d6f931374aeda56e9212736c4f2060a4f77e872be316c8cc7374fb3d367bc1; [fresh raw](cam_phase92_counterfactual_source_2026-12-28.json.gz), [independent audit](cam_phase92_counterfactual_source_audit_2026-12-28.json). [Initial pilot](cam_phase92_initial_gate_pilot_2026-12-28.json.gz), [settling/length pilot](cam_phase92_settling_pilot_2026-12-28.json.gz), [matched physical pilot](cam_phase92_counterfactual_pilot_2026-12-28.json.gz). Pilot2 prior script recorded separately as an archival probe, not part of locked fresh experiment.


## Decision and next experiment

**Advance diagnostic contract, do not enable live query repetition or expand by default.** Access actually reaches physical native input, while the first eventful native readout prefers EOS even when context-sensitive logits change. Therefore the next scientific/engineering priority is native first-content vs EOS credit and source-conditioned representation geometry at the same actual legal first decision. Compare genuine training-only source-conditioned onset credit against matched norm/clock blind controls, check EOS at legitimate completed prefixes, retention and fresh opposite-value worlds; avoid forced EOS suppression, external logits, hard gating, or token injection. If no qualifying paired answer emerges, keep the intervention as diagnostic and refine the causal localization. Separately test a target-blind generic equal-inspected-record control before claiming access efficiency. The exact clock experiment suggests a native query-arrival scheduling/phase alignment problem, not permission to fake token events or bypass theta.

## Reproduction and tests

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.probes.cam_counterfactual_source_probe --seeds 971 977 983 --out /tmp/xc92.json`

`python -m tools.probes.cam_counterfactual_source_audit /tmp/xc92.json --out /tmp/xc92-audit.json`

Probes inspect actual native paths, no runtime hooks. Audit independently reconstructs interval+acquisition eligibility from training declarations, checks all opposite worlds, source ID admission and real physical token-index deltas, matched cue hashes/clock, query and raw argmax identity, exact unscoped negative control; test injects invalid expected, source leak, clock and unscoped output changes into actual archived pilot and verifies rejection.

Full CAM test selection `python -m pytest -q tests/test_cam_*.py`: **539 passed** (270.62 s) with one pre-existing anyio deprecation warning. The final expanded recorded-audit test independently passed after adding fresh assertions (1 passed, not additive). Python compilation passed. The prior 3425+8skip+15subtests full CPU and separate 1007 NightLab gates refer to byte-identical runtime source at LXXXVIII, not rerun here. New full GitHub CI requested by publication. No main modifications.

G3_tested=false; release_permitted=false.
