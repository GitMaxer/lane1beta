# Ziwago Innovation V4 — decision

## Decision

**Do not integrate the directed-order feature or preparation cross into production, and do not spend a live-generation run on either candidate.** The preregistered V4 screen did not select a candidate. The newly authorized model session is therefore left unused: a live run of a rejected feature would not distinguish the hypotheses the protocol set out to test. No production code, checkpoint, physiology, or global marker was changed.

The V3 and V4 workstreams were completed sequentially at the artifact level. They were not run as concurrent model jobs. V3.1 explicitly required no repeat model runs; V4’s live gate failed. No actual model invocation occurred in either workstream.

## Evidence

- The V4 offline screen used four existing TRAIN captures, seeds `20264000–20264003`, and family-held-out fits. Three seeds had sufficient support; `20264003` was `INSUFFICIENT_SUPPORT`. These are small, reused TRAIN families, not new independent prompts or a free-generation evaluation.
- First-token correct counts on the three supported seeds were: `span 14/36`, `raster 16/36`, `memory_only 16/36`, `linear 9/36`, `symmetric 7/36`, `order 5/36`, and `full 9/36`. Thus the primary `full` candidate failed the preregistered majority-of-seeds comparison against `span` and `linear`. It also did not improve first-token accuracy over span in aggregate. Its lower mean fresh NLL (`~1.583` vs `~1.599` for span) does not override the failed primary first-token criterion.
- Paired first-token outcomes were `full` vs `span`: 1 win / 6 losses / 29 ties; `full` vs `linear`: 1 / 1 / 34; `full` vs `symmetric`: 2 / 0 / 34. Ties are not wins. `full` did not win on a majority of supported seeds against both required controls.
- The only permitted reserve, `prep_cross`, is not an active candidate: detailed boundary tracing found zero preparation ticks, zero final-zone winners, and zero non-silent preparation cells across all four seeds. Its predictions and scores therefore match the non-preparation `linear` mode; no preparation information reached the readout.
- The order implementation passed the independent quadratic reference (`256` windows; maximum absolute raw-kernel error `3.73e-14`) and synthetic invariants. But the physical reversal control left fitted predictions unchanged on supported seeds. This verifies algebraic consistency, not useful order information.
- Capacity tracing on the fixed `train:0` family localized some ambiguity before the readout. In seeds `20264000` and `20264003`, cross-target representation collisions were already present in masked Mesh activity and persisted through `E`, `E@T`, span and full readout. The first-position subset had 2/4 and 2/4 unique vectors respectively, with 2 and 3 zero vectors. By contrast, seeds `20264001` and `20264002` retained 4/4 unique first-position vectors at every traced stage. This is a per-family diagnostic, not proof of a universal cause.
- Uniform time means were much more ill-conditioned than event sequences in some seeds (for example, `mean_after_E` condition number about `6032` vs `7.0` for `after_E_sequence` on seed `20264001`). This is evidence that averaging can discard useful temporal separation; it does not establish that the ordered V4 feature improves held-out language decisions.
- V4 independent rescore matched all 56 persisted seed/mode results. The 14 V4 tests passed; the Torch bridge check passed 63 tensor/VJP and mock-rollback checks. It did not instantiate a real SLL or run generation.

## V3 status retained

The V3.1 raw audit remains **INCOMPLETE**: 10 admissible records and 6 provenance rejections. The rejected entries are paired-state fit heads, not ordinary `fit_scope=all` heads. The accepted settings show no archived teacher/free feature mismatch, but hidden state and RNG parity remain unknown; correct standalone first-token behavior is not established. The V3 evidence and `night_subset.zip` remain separate, byte-verified deliverables. Forty-six absolute local paths are retained in the subset contracts and must be adapted by its recipient.

## Next hypothesis and falsifier

**Next hypothesis:** first-token failures are limited by whether the earliest physical window supplies a nonzero, target-distinguishing zonal event pattern; later transformations cannot reconstruct distinctions absent at masked Mesh input. Test this on new TRAIN families and new seeds with the same frozen readout. Preserve neuron identity and report masked-activity, `E`, `E@T`, and span features on the same physical windows.

**Falsifier:** across adequately supported new families, if masked Mesh inputs are nonzero and uniquely distinguish every target class but the same collisions first appear only after a later transform, the proposed early-event bottleneck is false and that first downstream transform becomes the target for a controlled intervention.

No live candidate is selected by this V4 result. Any future model session should begin only after a new preregistered candidate and controls meet the stated evidence gate.
