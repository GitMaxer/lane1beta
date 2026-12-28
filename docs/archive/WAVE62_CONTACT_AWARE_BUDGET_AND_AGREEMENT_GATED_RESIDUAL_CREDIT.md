# Wave62 — Contact-Aware Budget & Agreement-Gated Residual Credit

Research / diagnostic only. Source Wave61 (`53c4de1496b5ff1bd3f51afd0e505f749fd0d9e5`) and two measured artifacts in the Wave61 report. No master/checkpoint change, automatic policy selection, held-out fit, or surrogate quality.

## Hypotheses and fixed controls

Wave61 demonstrated native residual credit but reduced immediate free recall in both seeds (stored 2/4 vs 3/4 and 1/4 vs 2/4); post-hold effects were opposite across seeds. Strict/borrow replay had zero native selection changes, and seed 29/30 remained 0.00892275 L1 below cap due to low *all-cohort* opportunity at last slot. Distinguish shared physical opportunity from many candidate records. Test whether a bounded early release improves utilization while preserving repeated cycles, and whether a conservative past-only agreement dose mitigates the stored residual training tradeoff.

- Unique contact union: OR actual active presynaptic cues per native column, run the **same** read-only replay opportunity kernel once on their union. Counts/tagged/positive/L1 deduplicate contacts across records. Compare maximum individual cue L1, candidate-summed L1, union L1, and max fraction of union. The union is not itself a replayable record, a prediction of future availability, or an extra write. For the adaptive policy, use the actual native first selected record's pre-scan capacity, not the union, to avoid impossible multi-record capacity claims.
- Physical cumulative budget: compare equal release to fixed half-slice lead and adaptive half-slice lead. Each cycle's baseline is `0.2 * cycle / 6`. Fixed mode releases up to half one equal slice in advance, adaptive mode starts at equal release and may lead **once on the first permitted native NREM scan**, only by `min(half_slice, max(0, selected_preview - current_remaining))`, ignoring <=1e-6. Preserve native selection, physiology, tag persistence and the post-cortical exact prewrite bound. Cumulative release monotone, never exceeds 0.2, exactly 0.2 at final cycle, no extra physical ticks. A lead consumes part of a future allowance, not new mass. Accounting records initial release, actual decision tick, selected preview and eventual actual L1. No guaranteed equal actual transfer; only compare mass matched when actual L1 agrees.
- Agreement-gated stored residual teacher: the three training arms from the identical sealed two-round bank are passive, ordinary stored (Wave61), and stored with dose `alpha = alpha_Wave60 * max(0, cosine(stored_residual, live_residual))`. Both residuals are actual previous-window vectors orthogonal to the existing cue basis; unique prefix/CA3 gate and norm preservation unchanged; zero or negative agreement abstains. No target, post-Mesh logits or new teacher gain, no changes to Wave61 physical/eligibility contract. All read-only evaluation arms remain unchanged. Paired first intervention separates causal local effect; later histories may diverge. Passive free recall after 48-tick awake hold tests whether learning persisted without reinstatement.
- Same native protocol: 4 train cases in 2 families, 6 protected held-out; two seed pairs 19/20, 29/30. 128 common acquisition ticks, 3x64 matched training ticks, 6 independent waits x 48 ticks (including three awake controls and three sleep branches from passive-trained anchor), 608 experimental ticks per seed. Evaluate all train/protected exact sequences and report outcomes even if negative, real eligibility and L1 receipts, source rollback. CPU native CI; no heavy host training.

## Verification

Local pure contracts 4/4 plus Wave61 5/5 and Wave60 4/4, compilation passed. `.github/workflows/wave62.yml` runs two independent native fixtures and real union/orthogonal-residual kernel tests. Both native jobs **passed**.

## Native measured results (2026-12-29)

Source [`accec93cc0e3ab36783a03fe257efa547f64e478`](https://github.com/GitMaxer/lane1beta/commit/accec93cc0e3ab36783a03fe257efa547f64e478), run [52398755117](https://github.com/GitMaxer/lane1beta/actions/runs/52398755117). ZIP SHA-256 verified against GitHub metadata: primary `1f81ae6bb1c6d282686a42df4bd7921027cf02ecce41e0e198f714c3880f53a2` (artifact 18092063429), replication `9e75edfc83e75f22661de6a041f6bd88682b04e18b0121af2616a8b3b9009453` (artifact 18092629737). Each field below is under `arms.fixed.contact_budget.experiment` unless noted. 608 physical experimental ticks per seed; 7686/8448 evaluation ticks (top-level `eval_executed_ticks`); matched clocks, bank provenance and exact source restoration passed both. No release permitted.

### Contact union and native pacing

| Seed | Policy | Actual transferred L1 | Captures | Positive cycles | Distinct fresh events | Final train exact |
|---|---|---:|---:|---:|---:|---:|
| 19/20 | Equal | 0.199999994598 | 6 | 6/6 | 3 | 2/4 |
| 19/20 | Fixed lead | 0.199999998324 | 8 | 6/6 | 4 | 2/4 |
| 19/20 | Adaptive lead | 0.199999998324 | 6 | 6/6 | 3 | 2/4 |
| 29/30 | Equal | 0.191077248193 | 8 | 6/6 | 4 | 2/4 |
| 29/30 | Fixed lead | 0.199999994133 | 7 | 6/6 | 4 | 2/4 |
| 29/30 | Adaptive lead | 0.199999994133 | 7 | 6/6 | 4 | 2/4 |

`capacity.by_branch`, `capacity_branches.*.cycles.*.native_captures`, `recall`. All protected exact = 0/6 at all cycles. Primary equal/lead mass matched within 1e-6; all three exact recall trajectories identical (2,3,3,2,2,2 /4). Replication gain +0.008922745939 L1 (95.5386% -> ~100% cap), equal/lead actual mass **unmatched**; exact trajectories still identical (0,2,2,2,2,2 /4). Both leads reached cap on both seeds; adaptive matched fixed actual volume while avoiding two extra captures primary and matching capture count replication. Relative to equal baseline, adaptive achieved the same cap on primary with same capture count, improved actual mass and reduced captures by one on replication. Fixed had a higher distinct event count than adaptive on primary (4 vs 3), so **no universal dominance or measured speech-quality gain**. No more physical ticks, no cap increase; do not infer energy savings from capture count without measured energy costs. Adaptive CPU computation overhead not benchmarked.

| Last baseline capture | Records | Unique mutable contacts | Tagged | Tagged-fast | Positive | Union L1 | Sum of candidate L1 | Sum / union |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 19/20 tick 375 | 73 | 7426 | 6257 | 89 | 85 | 0.038493517786 | 2.790229341015 | 72.4857x |
| 29/30 tick 382 | 69 | 7396 | 6183 | 17 | 16 | 0.005565370433 | 0.383377725258 | 68.8863x |

`capacity.by_branch.paced_persistent.last_contact_union`. At **every recorded capture in all six pacing branches** max individual cue preview / unique union preview = 1.0; this is direct evidence of opportunity overlap for existing native candidate cues on this fixture, not evidence that episodes are semantically identical. Seed 29/30 baseline positive contact count falls 292 -> 16, union 0.196406327188 -> 0.005565370433. The same seed lead's final union 0.022848651744, positive contacts 42. The capped half-slice changes when physical capture happens, yielding different contact histories. Primary adaptive cycle 5 released only 0.013184801054 early rather than forced 0.016666666667, with release 0.179851467721 and cap attained in cycle 6. This is actual capacity-conditioned control, not a fixed schedule under a different name. Primary fixed lead captures four distinct fresh events vs adaptive three, even at matched mass.

### Agreement-gated residual credit

| Seed | Teacher | Applied positions / scored / credited physical ticks | Alpha sum | Passive exact after training -> after awake hold |
|---|---|---|---:|---|
| 19/20 | Observe | 0 / 0 / 0 | 0 | 3/4 -> 2/4 |
| 19/20 | Stored | 12 / 12 / 24 | 3.0 | 2/4 -> 3/4 |
| 19/20 | Agreement | 10 / 9 / 18 | 0.523291609692 | 1/4 -> 1/4 |
| 29/30 | Observe | 0 / 0 / 0 | 0 | 2/4 -> 2/4 |
| 29/30 | Stored | 11 / 10 / 20 | 2.75 | 1/4 -> 1/4 |
| 29/30 | Agreement | 12 / 11 / 22 | 0.833134568839 | 2/4 -> 2/4 |

`learning_arms.*.training.counts`, `residual_dose`, `trained.panels.residual_observe`, `awake_hold.final_residual.panels.residual_observe`. Counts in table reflect only residual-applied windows, not all native teacher credit; passive teacher credited 32 ticks per seed. Gated unqualified dose sums 2.75 and 3.0, with 1 and 0 agreement abstentions; actual gated alpha sums reduced to ~19.0% and 27.8% of those respective bounds. All protected exact 0/6 at both endpoints, all three read-only probes agree on exact counts. No reliable benefit: gate harmed primary relative to passive stored or observe, replicated recovery to passive baseline only on second seed. No automatic promotion.

Causal qualification: the first primary gated `applied` at position 1 had alpha 0.002407888907, cosine 0.009631555626; **input, score, eligibility and native update were identical** to passive. The next position 2 (alpha 0.073077517474) differed in all four, with preceding positions equal on the logged fields. Replication first gated intervention at position 1 differed on all four, after matched onset. Total gated-applied input differences vs passive: 9/10 primary and 8/12 replication; later histories may diverge, so count is descriptive, not isolated causal evidence. `teacher_comparison` and `learning_arms.*.lessons.*.positions.*.wave61_residual_learning`. Do not equate continuous cue `applied` with a physically distinct Mesh input. `flat.py:2047-2069` transmits the analog mesh state through temporal encode/decode; exact disappearance of a small dose motivates a codec-aware pre/post-event fingerprint and bounded qualification (not a proven quantization diagnosis yet). Cross-run passive inputs and predicted IDs match 48/48 both seeds; primary score hashes match only 1/48 and paired lesson hashes 0/12 vs Wave61, replication all 48 positions and 12 paired hashes match. Within-run anchor rollback exact; no asserted deterministic cross-run primary numerical state.

### Verbatim passive recall after awake hold

JSON `response` values serialized as quoted strings, case IDs abbreviated. No rescoring.


primary teacher:

| Case | Observe | Stored | Agreement |
|---|---|---|---|
| protected/a | `""` | `""` | `""` |
| protected/b | `""` | `""` | `""` |
| protected/dev-48ea09fa73b… | `"Person 4."` | `"Agent 3."` | `"Person.."` |
| protected/dev-a8106e554b6… | `"Person.."` | `"Person"` | `"Person.."` |
| protected/reserve-15d2e72… | `"."` | `"."` | `"."` |
| protected/reserve-b2b1891… | `"Agent.."` | `"Agent.."` | `"."` |
| train/2c5cb9b1f9d380116e5… | `"Agent.."` | `"Agent.."` | `"Agent.."` |
| train/e7a9835b861d80e3276… | `"Person 2."` | `"Person 2."` | `"Person 2."` |
| train/2ec9a94d210e1cfdabd… | `"Agent.."` | `"Agent 3."` | `"Agent.."` |
| train/7ff277304bbaaf33029… | `"Person 4."` | `"Person 4."` | `"Person.."` |

primary final sleep:

| Case | Equal | Fixed | Adaptive |
|---|---|---|---|
| protected/a | `""` | `""` | `""` |
| protected/b | `""` | `""` | `""` |
| protected/dev-48ea09fa73b… | `"Agent.."` | `"Agent.."` | `"Agent.."` |
| protected/dev-a8106e554b6… | `"Person.."` | `"Person.."` | `"Person.."` |
| protected/reserve-15d2e72… | `""` | `""` | `""` |
| protected/reserve-b2b1891… | `"Agent.."` | `"Agent.."` | `"Agent.."` |
| train/2c5cb9b1f9d380116e5… | `"Agent.."` | `"Agent.."` | `"Agent.."` |
| train/e7a9835b861d80e3276… | `"Person 2."` | `"Person 2."` | `"Person 2."` |
| train/2ec9a94d210e1cfdabd… | `"Agent.."` | `"Agent.."` | `"Agent.."` |
| train/7ff277304bbaaf33029… | `"Person 4."` | `"Person 4."` | `"Person 4."` |


replication teacher:

| Case | Observe | Stored | Agreement |
|---|---|---|---|
| protected/a | `"."` | `"."` | `"."` |
| protected/b | `"."` | `"."` | `"."` |
| protected/dev-48ea09fa73b… | `"Person."` | `"Agent."` | `"Agent.."` |
| protected/dev-a8106e554b6… | `"Person.."` | `"."` | `"Person.."` |
| protected/reserve-15d2e72… | `"Person.."` | `"."` | `"Person.."` |
| protected/reserve-b2b1891… | `"Agent.."` | `"Agent."` | `"Agent.."` |
| train/2c5cb9b1f9d380116e5… | `"Agent."` | `"Agent."` | `"Agent."` |
| train/e7a9835b861d80e3276… | `"Person 2."` | `"Person"` | `"Person 2."` |
| train/2ec9a94d210e1cfdabd… | `"Agent.."` | `"Agent."` | `"Agent.."` |
| train/7ff277304bbaaf33029… | `"Person 4."` | `"Person 4."` | `"Person 4."` |

replication final sleep:

| Case | Equal | Fixed | Adaptive |
|---|---|---|---|
| protected/a | `"."` | `"."` | `"."` |
| protected/b | `"."` | `"."` | `"."` |
| protected/dev-48ea09fa73b… | `"Agent."` | `"Person."` | `"Person."` |
| protected/dev-a8106e554b6… | `"Person.."` | `"Person.."` | `"Person.."` |
| protected/reserve-15d2e72… | `"Person.."` | `"Person.."` | `"Person.."` |
| protected/reserve-b2b1891… | `"Agent.."` | `"Agent.."` | `"Agent.."` |
| train/2c5cb9b1f9d380116e5… | `"Agent."` | `"Agent."` | `"Agent."` |
| train/e7a9835b861d80e3276… | `"Person 2."` | `"Person 2."` | `"Person 2."` |
| train/2ec9a94d210e1cfdabd… | `"Agent.."` | `"Agent.."` | `"Agent.."` |
| train/7ff277304bbaaf33029… | `"Person 4."` | `"Person 4."` | `"Person 4."` |

