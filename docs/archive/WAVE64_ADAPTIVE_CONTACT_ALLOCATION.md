# Wave64 — Adaptive Contact Allocation & Capacity-Aware Specialization

Research / diagnostic only; independent contact intervention, no integrated codec intervention in this comparison. Wave63A measured 100% → 32.4%/28.1% max fresh candidate/union at the same first scan, but strict and fallback used only 60.7–75.6% of the 0.20 L1 replay cap. Wave64 tests if native capacity-aware selection and a bounded post-first support partition mitigate that tradeoff without new physical ticks.

## Predeclared design

Four sleep branches from the same passive-trained anchor:
- Adaptive lead (Wave62/63A unrestricted observe).
- Wave63A fallback (post mask when post capacity is positive, full cue only when it is zero).
- Capacity post: use native same-class capacity ranking from Wave61, with strictly post-qualified mass only (support share zero).
- Adaptive post: same native ranking, but disjoint post and non-post support pools. Always allocate all available post mass first up to released allowance. Only if native post capacity fails to fill that allowance by more than tolerance, allocate additional support up to the lesser of actual deficit and 50% of that capture's remaining released allowance. A zero-post record may use bounded support, never unrestricted fallback. This is a cap on support relative to current allowance, **not** a guaranteed 50% post fraction of actual transfer.

Read actual per-record full/post opportunity and the physical NREM clock; nominal remaining slots are an estimate, not guaranteed. Rank within same cohort/lane/event-debt class from Wave61, no borrowing or priority rewrite. Pre-scan forecast may consider only the remaining released allowance plus the existing half-slice lead limit if the first permitted native decision has not yet occurred. At physical prewrite, recompute exact representable L1 using the actual current tensors and actual released allowance; binary search two independent factors on disjoint masks using native `plan_capture`. No post capacity is displaced by support. No per-contact factor above native, no write outside respective mask, no tag consumption without actual transfer. Carried records have no post receipt and retain native capture. The single native tick/queue removal and combined audited transfer remain unchanged. Actual split factors, caps, predicted and realized per-partition L1 and per-column receipts are reconciled. The combined scalar factor is the maximum of the two partition factors, not a uniform factor. Pre-scan eligible union is not a forecast of the capped transfer.

Matched independent seeds 19/20 and 29/30, 4 train cases in 2 families and 6 protected held-out. Preserve two common acquisition rounds, three Wave62 teacher arms (no codec intervention), four independent sleep and three awake-hold branches of six natural 8-tick cycles, 656 total physical experimental ticks per seed. The 0.20 L1 cumulative cap and half-slice lead remain unchanged. Record actual free response, actual fresh post/support mass, distinct fresh events, positive captures, saturation and complete rollback. Compare mass-matched quality only if actual L1 agrees within tolerance; no efficiency or release claim from a transfer forecast. Stage B is tested independently.

## Verification

18 local pure contracts passed (5 new + 13 prior), compile passed. Native excitatory/inhibitory disjoint partition tests and both matched physical fixtures configured in `.github/workflows/wave64.yml`; native results pending. No master/checkpoint promotion.
