# V632 — A-only contextual role localization audit

**Completed input-only audit**, not a native generation or learning qualification. Motivation: all coupled B success in V630/V631 on form2; V630 raw role resolver counts original open_unique6/open_missing12 for 18 B. Verified causal input-geometry localization with actual public GPT2 BPE + actual owner VSA vectors and two seeds 6297/6301, no pretrained weights. Readout W never fit to any heldout answer.

- Original: five A training input forms, direct crossform anchors.
- Expanded: twelve A input-only forms (contrast fillers 113–118; no novel B fillers or labels).
- Guarded: expanded map, learned intersection of positive context fingerprints absent from input-only negative contrasts. Exactly one marker; conservative lexical context **gate**, not semantic understanding. Absence declines experimental relocation, not a forced refusal or output suppression.
- Aligned LCS alternatives measured as controls; not selected for native use.
- Old B reserve forms treated as **dev input observations**; fresh forms/new filler panel and unrelated/two-role negative inputs disjoint from training. Actual position derived from decoded BPE only for audit scoring.

Per seed (both identical):

| Cohort | Original direct | Expanded direct | Guarded expanded direct | Guarded aligned | Denominator |
|---|---:|---:|---:|---:|---:|
| Previous dev forms | 6 | 18 | 18 | 6 | 18 |
| Fresh input forms | 18 | 24 | 18 | 12 | 30 |
| Unrelated negatives correctly declined | 6 | 0 | 24 | 24 | 24 |
| Two roles correctly declined | 6 | 6 | 6 | 6 | 6 |

Expanded direct increases coverage but introduces false localization on all unrelated inputs. Guard correctly declines all unrelated and two-role negatives, restores all previously problematic dev forms, but **does not improve aggregate fresh form recall** (18/30), because it misses a synonym/abbreviation form and other unsupported phrasing. Raw inputs/receipts in seed JSON. This is not a learned parser; no inference answer routing and no claim of native speech quality. Next V633 same-owner actual generation at fixed W, original versus guarded expanded input phase, both previous dev and newly declared reserve forms, with no B answer involvement in calibration. Select V631 slab training unchanged for this diagnostic. Only if native transfer improves, revisit equal-visit form-diversity curriculum.

Primary background: Kleyko et al. [HDC/VSA Part I](https://arxiv.org/abs/2111.06077), [Part II IBM research](https://research.ibm.com/publications/a-survey-on-hyperdimensional-computing-aka-vector-symbolic-architectures-part-ii-applications-cognitive-models-and-challenges); role/filler representations motivate disentanglement, not a claim of equivalence or hardware advantage. Further methodological form-diversity references in [V632 research notes](../native_form_replay_v632/RESEARCH_NOTES.md). Two input guard and two form-inventory pure tests passed. 380 passed +11 subtests selected detached main research overlay, native runtime byte-unchanged.
