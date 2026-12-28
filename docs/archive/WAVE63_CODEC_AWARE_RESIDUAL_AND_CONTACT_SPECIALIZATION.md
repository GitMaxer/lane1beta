# Wave63 — Codec-Aware Residual Qualification & Synaptic Contact Specialization

Research / diagnostic only. Parent Wave62 report commit `75c1206ee275d9d174f6fe034e7b814b1973d6f6`. The two independent native Wave62 seeds reached the 0.20 L1 replay cap with adaptive lead, but all recorded pre-cue contact unions had max-single/union=1.0; the first primary agreement-gated intervention changed the analogue input without changing the transmitted input, score, eligibility or update. No universal residual learning improvement was established. Test the actual physical interfaces separately.

## Independent Stage A: native contact specialization, codec kernel only

The Flat integration is not included in this stage. Wave62 teacher arms are unchanged (observe, ordinary stored, agreement-gated stored), so the native retention experiment isolates contact specialization. The standalone codec kernel is tested on the real TTFS implementation, not as evidence of integrated teacher behavior. The full proposed codec qualification protocol below remains a separate future integration.

## Predeclared full protocol (codec integration deferred in Stage A)

- **Codec-aware qualification**: passive, Wave62 agreement, and agreement + smallest distinguishable dose on the fixed grid (0.25, 0.5, 1) times the original agreement dose. Compute all trial mesh vectors from the exact same pre-forward state; isolated copies of the actual deterministic host TTFS codec produce raster and decoded vector. Use both actual raster difference and decoded input difference, not analogue distance alone. If all trials are physically code-null, abstain; no dose can exceed Wave62's authorized dose. Match the native actual raster and presented input hashes against the selected preview. No target, scores, future activity, RNG draws, extra native forward or teacher change. Only normal codec mode is admitted; noisy codec operation is unqualified. An input difference does not itself imply useful learning.
- **Contact specialization**: pin the last active physical frame per zone in each genuinely scored/admitted fresh presentation; the post events and exact stored afferent hash authorize an intersection of native pre cue, post activity, mutable tags and representable transfer. Older carried records have no post receipt and retain their original semantics. From one common passive-trained anchor compare adaptive lead + observation (original selection/writes), strict post restriction, and post restriction with explicit per-record fallback when native restricted opportunity is empty. No synthetic event labels, fabricated tags, priority rewrites or queue writes. Keep the actual selection and prewrite mass bound consistent with the mask; audit that weights, tags and optional scaffold outside it do not change. Measure deduplicated full, post, and effective unions separately (fresh-only unions exclude carried cues). Selection is based on native physical opportunity, not correctness. A mask is a physical contact restriction, not proof of semantic specialization.
- The native retention experiment preserves the six 8-tick natural sleep/awake cycles, 0.20 L1 cap and bounded adaptive half-slice lead, existing native credit and read-only panels. Four training cases (two families) and six disjoint protected cases from two independent initialization seed pairs 19/20 and 29/30. 128 acquisition + three 64-tick teacher branches + six 48-tick waits = 608 experimental ticks per seed. Report actual free recall, physical eligibility and actual transferred mass, not surrogate gains. Exact rollback required.

## Verification

Local Python compilation passed. Native CPU torch tests and two matched fixtures are configured in `.github/workflows/wave63.yml`. Both native CPU jobs passed; the actual Flat teacher integration is not part of this commit; no claim of quality improvement or policy promotion, and master/checkpoints remain unchanged.

## Measured Stage A — 2026-12-29

Source [8649af95a6cf54110620ab53cc0af5391ea3f00c](https://github.com/GitMaxer/lane1beta/commit/8649af95a6cf54110620ab53cc0af5391ea3f00c), run [52408966300](https://github.com/GitMaxer/lane1beta/actions/runs/52408966300). Both job conclusions success. Per seed: 25 native kernel/contract tests + 1 matched retention fixture passed (166.24 s primary, 244.08 s replication for retention test). ZIP SHA-256 verified against GitHub metadata: primary artifact 18098455928 `5084c67d8facbfe9ac213557b4e622869309912ede83bf30d276c1e29622aa80`; replication artifact 18096498589 `3fb7596dec8a6cd324d7c33cb662b305f3f2198462b021180fa83697b8e56eb1`. Every field below is from the actual JSON under `arms.fixed.codec_specialization.experiment`, except top-level evaluation clock. Each seed: 608 physical experimental ticks, 7740/8478 evaluation ticks, exact rollback, 16 sealed bank addresses, 47/45 contact receipts from scored/admitted common acquisitions + passive teacher. Every branch executed six matched natural retention cycles, all protected free recall remains 0/6. Flat integration remains explicitly `codec_integration=kernel_only_not_connected_to_flat`.

### Same-history first post-contact opportunity

At the common starting scan, all three capacity arms have identical full and post opportunity, before any policy selection or capture. These are native tagged contacts with representable fast-to-slow L1 at the native factor, deduplicated across fresh cues only.

| Seed | Full fresh union L1 | Post fresh union L1 | Retained union | Max single / union, full → post | Positive fresh candidates, full → post |
|---|---:|---:|---:|---:|---:|
| 19/20 | 0.185170501471 | 0.184113197029 | 99.43% | 1.0 → 0.324329703206 | 47 → 37 |
| 29/30 | 0.196406058967 | 0.178504236042 | 90.89% | 1.0 → 0.280852502958 | 45 → 36 |

`capacity_branches.*.cycles[0].native_scans[0].contact_specialization`. This is evidence that physical last-active-window post masks differentiate shared presynaptic cues: each largest restricted candidate now covers only a fraction of the fresh union. It does **not** establish semantic separation, unique ownership, or a full-queue effect when carried records retain unrestricted masks. Every recorded full fresh scan in every arm had max-single/union=1.0. In observe mode the hypothetical post-only ratio stayed within 0.3243–0.3709 / 0.2809–0.4117. Under actual strict restriction it rose to 0.9988 / 0.5863 at the last scan; fallback to 0.9978 / 0.7361. Depleted opportunity can concentrate again.

### Actual native transfer and recall

| Seed | Policy | Actual transferred L1 | % of 0.2 cap | Positive captures / cycles | Distinct fresh events | Final train exact |
|---|---|---:|---:|---:|---:|---:|
| 19/20 | Observe / adaptive lead | 0.199999998324 | 100.00 | 6 / 6 | 3 | 2/4 |
| 19/20 | Post strict | 0.121352872811 | 60.68 | 12 / 6 | 4 | 2/4 |
| 19/20 | Post fallback | 0.121915481053 | 60.96 | 12 / 6 | 4 | 2/4 |
| 29/30 | Observe / adaptive lead | 0.199999998324 | 100.00 | 6 / 6 | 3 | 2/4 |
| 29/30 | Post strict | 0.143150732387 | 71.58 | 12 / 6 | 3 | 2/4 |
| 29/30 | Post fallback | 0.151170211378 | 75.59 | 11 / 6 | 4 | 2/4 |

`capacity.by_branch`, `capacity_branches.*.cycles.*.native_captures`, `recall`. All 59 captures across both seeds passed cue-boundary/consumption audits (zero changes outside cue and zero consumed tags without transfer), no unauthorized post-mask writes, budget bound and cycle reconciliation. Strict fresh selections were all restricted (6 each); fallback fresh selections were 5 restricted + 1 fallback / 3 restricted + 3 fallback; carried selections retain native cue. All policies completed six positive cycles. Recall trajectory for all three arms on primary: 2,3,3,2,2,2 /4; replication: 0,2,2,2,2,2 /4. Protected 0/6 throughout. Fallback increased distinct fresh events 3 → 4 on both, but actual mass dropped by 39.04% / 24.41% vs observe; strict dropped by 39.32% / 28.42%. No matched-mass quality conclusion, no energy efficiency claim (more captures, no measured saving), no automatic promotion. Fallback partially restores mass over strict, not cap.

These contrasts are within each seed's exact common Wave63A anchor. The Wave62 and Wave63A exported anchor digests differ; the previous wave is historical context, not a byte-identical across-wave counterfactual. The primary control capture schedule is numerically identical to Wave62; replication reached the same cap with 6 rather than 7 captures, so do not ascribe the difference to observation alone.

### Codec kernel and next experiment

The real host TTFS kernel test showed a 0.005 analogue difference quantized away, 0.01 yielded a distinct decoded vector and selected the half-grid dose; a small candidate remained code-null and abstained. The codec's live reports were unchanged by read-only previews. These are standalone real-codec tests, not integrated teacher evidence; source Flat remained Wave62. Native Wave62 teacher arms reconfirmed passive/ordinary/gated exact awake-retained count 2/3/1 (primary), 2/1/2 (replication) out of 4. Future Stage B must compare the original Wave62 agreement dose with same-history raster-qualified dose in the actual language forward and hash-bind selected raster/input to native eligibility, before drawing any learning conclusion.

A subsequent contact experiment should consider evidence-aware graded masks or bounded per-record capacity fallback: preserve actual post-qualified transfer as a preferred fraction while allowing bounded non-post headroom only when the physical release deficit persists, keeping the total cap and measuring actual mass, separate from the codec intervention. Predeclare comparison and prove match before attributing retention improvements.
