# Y449 — Exact protected score geometry, full-vocabulary margin feasibility, and actual source-collapse certificate

**Status:** detached mathematical reference and read-only native snapshot audit only. No projector/encoder/owner changes, no external answer lookup, no direct token or EOS injection. Actual evidence shows two distinct failures: the source distinction disappears *before* CA3 cleanup, and a later projector change shifts the common trajectory to premature EOS. Repairing only the projector cannot learn distinct source answers on the observed identical rows.

## SLL contract and exact coordinate model

Stock `ziwago/cortex/spiking_language.py` takes actual event frames, zeros decoder-disallowed/eventless Mesh ticks, forms 4 time bins, projects Mesh population through `mesh_vector_encoder` (256D) then `temporal_encoder` (128D/bin), normalizes only the 512D direction block and retains four amplitude/rate features. Native coincidence SLL supplies its actual history/role/onset representation and any configured extension. The model's final `decoder_input(features)` may additionally project out a frozen unit direction (`I-uuᵀ`), and the ordered decoder scores are *exactly* `x @ w_projector`. Therefore the reference consumes **final actual read rows** `x`; it does not normalize them, invent a surrogate from a nominal cue, or assume unit norm of the learned weights. Encoders, axis, vocabulary order, native owner and trajectory must be pinned; changing encoder/history invalidates the static row constraints. Actual native learning refuses eventless Mesh receipts, so the reference refuses eventless FIT/CAL or protected observations. A first-step immediate EOS failure is not an EOS training target.

Y295/Y312 demonstrated true physical state/trajectory and native update effects must be distinguished: frozen decoder/encoder, event-qualified native Mesh acquisition did not qualify; returning to original physiology restored much error without new writes. Y361's successful protected monotonic updates were independent mutable M on observed trajectories, not a proof of native speech. This stage preserves those distinctions, rather than treating independent M success as evidence of SLL learning.

Let `W∈R^(d×V)` be actual ordered projector, `A` protected old read rows, `X` new read rows. Strict positive full-vocab margins require for each observed target y (first content token, or genuinely terminal natural EOS):

`x_i (W_y − W_j + ΔW_y − ΔW_j) ≥ m_i` for **every** `j≠y`, including EOS at content steps and all content competitors at terminal EOS. Protected rows require `A ΔW=0` when the old baseline already qualifies. Protecting a failed B baseline's old scores is not repair. If restoring a witnessed old score target `T_A`, solve `A ΔW=T_A−AW` first.

### Exact equalities and rank

The minimum Frobenius solution in real coordinates is `Δ_A=A⁺(T_A−AW)`, with residual consistency check. Let `P=I−A⁺A` and `Z=XP`. For specified new score target `T_X`, solve `Δ_N=Z⁺(T_X−X(W+Δ_A))` in the old nullspace. `Δ_A` and `Δ_N` are orthogonal; `Δ=Δ_A+Δ_N` is the minimum-Frobenius solution of the joint compatible equalities. If target residual lies outside the corresponding row range, no exact solution at the resolved rank. SVD rank is numerical and reported with singular spectrum, absolute floor relative to original coordinates, residual and norm budget; no claim of symbolic exactness for arbitrary ill-conditioned matrices.

For margin constraints only, write `Δ=V_r^T B` where `V_r` spans actual projected new rows. Restrict changes to columns that occur as witnessed FIT targets (no arbitrary non-target edits). Every other competitor column is frozen, so its full set of inequalities is represented *exactly within this restricted class* by the actual maximum non-target score on each row; all other target columns are retained separately. Solve minimum `1/2 ||B||_F²` subject to linear margins `H b≥h`. Numerical feasibility LP and KKT conditions (`b=Hᵀλ`, `λ≥0`, primal slack, complementarity) certify the convex target-local solution at declared tolerance. Farkas separation is labeled **restricted** infeasibility, not a global impossibility. Post-cast FP32 represented columns undergo full-vocab fit/CAL recheck, norm and old-logit drift check. No candidate survives independent source/group/lineage-disjoint CAL failures; FIT/CAL thresholds are predeclared, no HELD tuning. Numerical FP64 algebra on represented FP32 weights does not guarantee bitwise Torch dot-product equality after future physical replay.

### Global necessary feasibility, actual norms

Under `||ΔW||_F≤B`, a row can improve any pairwise score by at most `√2 ||Px_i|| B` (no unit-norm assumption). For two distinct target classes y,z:

`(x_i−x_j)(W_y−W_z+ΔW_y−ΔW_z) ≥ m_i+m_j`.

The possible increment is bounded by `√2 ||P(x_i−x_j)|| B`. If requested improvement exceeds that bound, **any** update under stated protection/budget is infeasible (within numerical tolerance of projection). If `x_i=x_j` exactly, the left-hand side is zero for every possible W: contradictory positive margins impossible even *without* protection/budget. Same CA3 cue alone suggests aliasing but does not prove equal SLL rows; exact observed row equality does. Need representation separation upstream, not higher learning rate, larger vocabulary, EOS bias, or blind weight repair.

## Actual owner 27519: local snapshots + final native decoder rows

Read-only reanalysis of Y447 exact A/B projector matrices `[516,50257]` and four actual reciprocal projector-only conditions, retaining native encoders and actual causal receipt. **12/12 native raw score SHAs reproduced exactly** by Torch on actual read vectors and matching full ordered W. Four same-rest reciprocal first-row comparisons were bitwise exact. Across all four conditions, distinct sources `held-3` and `held-11` yield **identical actual decoder first-row bytes**, rank 1, difference norm 0 and protected-nullspace difference norm 0. No new-source correct target label is assumed: only the old successfully learned token 15317 and its observed natural EOS 50256 are recognized. New source wrong old answer and immediate EOS are negative observations, not acquisition targets. For any proposed distinct new content target, a positive-margin projector solution is mathematically impossible on these exact common first rows. One successful old source and two observed sources total are insufficient for source-disjoint calibration, so no fitted native candidate is issued.

| Actual old first-row condition | Old content margin vs all 50,257 tokens | EOS margin vs max non-EOS |
|---|---:|---:|
| A rest, A projector | +.125596 | −.125596 |
| A rest, B projector | −.824618 | +.817613 |
| B rest, A projector | +.139217 | −.139217 |
| B rest, B projector | −.932052 | +.768320 |

A projector yields old correct nonempty + natural EOS on both rest states; B projector immediate EOS on both rest states. Thus a real projector contribution to immediate EOS, independent of swapped encoders, now localized. The new source is still not distinguishable: same row, same logits. Read row norms near 2, not unit normalized. The old A content+terminal EOS anchor rows have actual rank 2, singular 2.665717 and .956864. Chunked static calculation of minimum all-vocab equality repair from B to witnessed A old scores on those fixed A rows gives Frobenius norm `.84603255` versus full A–B projector delta `.92438923`: `.83765346` of full delta squared lies in their span. Max original old score change `1.20952833`. Exact formula FP64 residual `5.93e−16`; represented FP32-weights score residual `1.03e−8`. No candidate tensor written. This is diagnostic score repair under fixed archived A rows, not a cure in B physiological/encoder state or proof of speech.

### Upstream localization

Actual CA3 wrapper records both source prompts have identical raw input SHA `a443949ff1…`, identical selected pole SHA `ac61cadcf8…`, pole 0 admitted, in all four conditions. Thus observed source collapse is already before cleanup. Real repository GPT2 BPE and stock `Flat.encode_text`/`clause_content_ids` in token-only fixture (fresh role binder, no owner mutation):

```
held-3  : [6358,262,15558,286,2723,2714,12,18,13]
held-11 : [6358,262,15558,286,2723,2714,12,1157,13]
content : [6358,15558,2723,2714]   # both
```

`'-'`, `'3'`, `'11'` fail the decoded-piece length≥3 rule. Common word `'held'` remains; stock `ca3_sdr_address` fallback for no surviving content cannot activate. Actual raw cue equality and this exact tokenizer path are independent corroboration, not a native qualification of a repair. Priority: preserve compound identity/numeric fragments by source-qualified token-span/address geometry, with full cue/source-disjoint controls and no direct answer-token leakage. Inspect both old acquisition and new query; do not simply add one digit token as an externally supplied identity. Then measure actual decoder row separability and margins before attempting protected projector plasticity.

## Executable tests and artifacts

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v` in this directory: **7/7 PASS**. Synthetic 50,257-column fixture full-vocab competitor token50000 (not hidden vocabulary restriction), old content+terminal EOS preservation, independent CAL full vocab pass, target/terminal EOS correct, FP32 old logits exactly unchanged, KKT threshold. Independent stacked-pseudoinverse equality oracle reproduces exact minimum solution; inconsistent row, zero norm budget, exact collision, insufficient budget, eventless and baseline-failure controls, independent CAL failure, source/lineage/group overlap, wrong representation, EOS-first or unwitnessed EOS refused. Target-local Farkas infeasibility labeled restricted. Changing actual feature amplitude changes solution, no normalization assumption. All tests are controlled fixture evidence, not native efficacy.

`native_audit.py` and `actual.json` retain exact score receipts, observed row hashes, full-vocab margins, static repair metrics, CA3 cleanup equality, tokenizer witness. Run with prior native row archive and local A/B projector snapshots (do not publish 100MB tensors):

```
PYTHONPATH=/path/to/lane1beta-beta OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python native_audit.py --rows prior_features.json --a prior.A_sll_local.pt --b prior.B_sll_local.pt --assets /path/to/lane1beta-beta --out actual.json
```

No new native ticks in this detached audit. No live weights, M, memory sources, main or shared branch edited here.
