# HMCE2 VSA 2.0 Stage 11 — Event-Anchored Temporal Geometry & Error-Correcting Cognitive Transport

Experimental donor. Parent Stage10 local commit
`6a0e558d9c8e6507268b92116200192db1f3b4b9` (subsequently published as
`5d555dd34910f85d0743cccf81d430934fe8b08c`, identical tree). Exact common Wave17 `71b25377522fa0ae8b27dd7034582876d52f50f7`.
No default runtime activation or checkpoint changes.

## Mechanisms

1. **Event time quotient.** An event ID and a reference ID each have two
   independently declared fixture instrument intervals. Intersect witnesses,
   reject missing/duplicated/conflicting times, then normalize their signed
   difference by a tolerance. Invariance under common translation and positive
   scaling; reversal if the two addresses swap. This represents observed
   source metadata, not language understanding, and timestamps are authored
   simulated source evidence. Text-only and timestamp-assisted lanes are
   scored separately, as are swapped, missing and contradictory witnesses.
   The text factor models fit multiple paraphrase families, select two
   calibrated local views, and calibrate their fused decision. None receives
   a held target label. Extra fit/cal examples confound comparison with
   Stage10, so compare an extended-cohort single-view ablation separately.
2. **Connected adaptive microzones.** Three independent fit source supports
   per canonical category. Keep canonical 64D schema and original typed
   simplex field. Sensor-region geometry can be a single centroid, three
   disjoint support lobes, or a graph with bounded source-supported edges
   whose midpoint is not nearer a negative support. Distances are to actual
   segments or vertices; calibration alone selects window, shape, score,
   margin, radius. Competing primary labels are annotations, not proof of
   axis absence. Fit, prior held and new held strings are separated. Report
   forced graph, lobes and single shape on same cohort, plus adaptive
   geometry, native and lexical controls. Sensor geometry does not itself
   add dimensions or assert a fact.
3. **Winner-margin locality.** At actual native MESH integration, reconstruct
   the current zonal and recurrent competition from the same-state stock
   native counterfactual and its observed release/chemical gains. Only
   awake cells with positive competitors within 25% relative margin
   qualify a transient existing-contact redistribution, at most 30% of
   smallest active row contact times source activation. Preserve row mass and
   sparse support. Current zonal versus recurrent contrast supplies preference;
   no held semantics, forced output, or invented spike. The slot sham
   preserves each same-state delta norm not closed-loop dose. Measure changes
   in actual final winner sources rather than presuppose them. Native recurrent
   teaching uses actual near-margin participating edges, observed residual
   credit and tick-aligned DA/NMDA chemistry; compare rotated credit norm.
4. **D1–D7 specialization.** Fit-only current-state native dendritic probe
   attenuates one alpha branch by 20% in a disposable copy at the same tick.
   Measure native conductance change then multiply by measured fit
   between/within-factor discrimination for branch assignment. The real tree
   alone feeds cortex. Train using observed HKB single-factor reference
   input plus actual sender eligibility, chemistry and prediction residual.
   Call the original DendriticTree.learn with unmodified exposure-time
   receipts on a donor copy and transfer only selected participating rows to
   the true owner. This is a selective transfer of native proposals, not a
   change to native learn and not fully isolated training from recurrent
   learning; held arms transfer recurrent and dendritic tensors separately.
   Rotated branch mapping and rotated recurrent residual are controls, not
   guaranteed equal realized weight changes. Verify exact parameter retention
   through unrelated input and rollback.
5. **Error-correcting partial readout.** Every factor has disjoint typed mask
   and must recover with both HKB widths agreeing. Never impute missing or
   conflicting factors. Actual D1–D7, MESH and spike readouts have independent
   fit and known/vague physical calibration; two calibrated physical views
   may agree on one factor, never promote it to factual authority. These
   correlated neural views are not independent witnesses. Compare raw,
   per-view qualified, selected best and two-view agreement; count correctness,
   wrongness and refusal per factor, not just closure. Test independently
   admitted text proposals, timestamp-assisted candidates, explicit external
   references separately; choose by admission not correctness.
   The public common discovery owner is not bypassed or changed, and there
   is no execution permission or inference fact write.

Actual input uses original hash-checked GPT2 assets and native token64.
Actual physical evaluation on fresh 2×128 common Flat, one CPU thread,
independent seeds. Decoder transfer probe is cross-domain exploratory: full
50,257-token free generation, three source reference interpretations and
a fresh prompt, stock/learned-branch/rotated-branch, no SLL-projector learning,
inference target, whitelist, or ngram. Two-token literal hits
are not dialogue competence.

## Reproduction

On Linux use a sequential CPU-only process (Windows-only limited_run.py
cannot be used here). Original common Wave17 checkout with Stage8–11
experimental donors, Stage8 environment and original GPT2 assets:
```sh
python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_stage11.test_stage11
python -m experiments.knowledge_core_unification.hmce.vsa2_stage11.semantic --out /tmp/semantic11.json --raw /tmp/semantic11.jsonl --seeds 8311 8317
python -m experiments.knowledge_core_unification.hmce.vsa2_stage11.native --out /tmp/native11.json --raw /tmp/native11.jsonl --semantic-raw /tmp/semantic11.jsonl --seeds 8311 8317
python -m experiments.knowledge_core_unification.hmce.vsa2_stage11.qualification --out /tmp/qualification11.json --raw /tmp/qualification11.jsonl --seeds 8311 8317
```
All raw physical/chemical/token traces, per-source outputs and individual
generation strings stay private; only aggregate evidence and reproducible
code may be published after authorization. Retain all errors and refusals.

The public aggregate uses named summary counts in aggregate.json and compact column-labelled per-seed native_readout JSON files. All zero-count columns remain explicit in the schema.

The aggregate exporter also counts actual near-margin recurrent winners,
zonal winners, eligible contacts, residual credit cells and changed-activity
ticks from the long-challenge trace, but never exports individual event
states or diagnostic predictions. Reproduce the aggregate from the three
summary files and the private qualification JSONL plus the regression log:
```sh
python -m experiments.knowledge_core_unification.hmce.vsa2_stage11.aggregate_metrics --prefix /tmp/stage11- --out /tmp/aggregate.json
```
Use the matching filenames (semantic.json, native.json, qualification.json,
qualification.jsonl and tests.log after the prefix).
