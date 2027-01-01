# Purple HKB held-source uncertainty gate and bounded recurrent feedback (2027-01-01)

## What is actually evaluated

Read-only current HKB source tree (shared synchronization checkpoint `780ba8d40ecbd8cc87ebb6a2f614712b097b3a7a`). All fields synthesized through actual `KnowledgeBody.write` source receipts and independent declared witness groups, exact Atlas and distributed M256/512 pages. No Flat physical execution, native source parser, spikes, readout, natural EOS, learned weights, or natural-language semantics. Small geometry perturbations are explicitly **only a paraphrase proxy**, not actual linguistic paraphrases.

Source contexts/IDs/groups mutually disjoint between train seeds55001/55003/55007, calibration55101/55103/55109, and held55201/55207/55211. Each seed has two distinct north/south contexts, actual bidirectional role data (same identity inventory different context), a real duplicate and an actual conflicted Atlas event. Each 124-case fixture repeated at D256/512; repeated widths are correlated, not new independent evidence. 744 rows each split, 2,232 total; 528 known positive and 216 unknown/negative per split. Positive true forward noisy, outlier, small perturbation, and missing-facet cues; independently observed real reverse-role fields. Negative unknown, wrong context/direction, two-source geometric mixtures, exact duplicate, and actual source conflict. Query truth labels never enter score computation.

[HKB current scalar](../hkb/content_scalar.py) and bounded content search queried for every case; exact full eligible-set count, ordered top16 keys and metric values (atol1e-10) agree with our temporary source-qualified bank in all 2,232 cases. No candidate read accepts a name or uses a known answer. M actually unbinds page bytes and compares all recovered fields against current source factual fields.

## Complete source verification

At each temporary batch bank build, enumerate scoped incidence keys independently from the current actual raw source `_active` rows, check each live Atlas pin, corroborated source field for each expected key through `joint.factual()`, and compare indexed frame status, target identity, anchor, events, groups, exact receipt pins, intervals and facets against independently exhaustive HKB source read. Require exact equality of all recovered qualified slot keys with the complete expected source field set; also every slot's source proof/mask and exact values (atol1e-8). This specifically closes the root adversarial observation: a coherently rehashed memory dropping the duplicate slot can pass existing `SealedMemory` and top retained proof check, but **the new bank refuses interference**. Rehashed missing-duplicate test 1/1; actual source retraction invalidates prior bank and removes withdrawn key after reacquire. Ordinary live HKB Atlas owner and journal trusted; no claim of arbitrary direct Python object/ledger tamper security, cryptographic group authentication or concurrent atomic snapshot. Role/context batch limited to 64 pages/64 qualified slots by default; expected source route entries bounded to 2×max_slots; excessive work refuses. All decoded fields/proofs in query-local immutable maps, no additional stored flat memory or default cache admission.

## Mechanisms

1. **Fixed exact scalar baseline**: existing HKB default distance, threshold .4, margin .01, coverage .5.
2. **Scalar calibrated**: same exact ranking, grid-selected absolute score, margin and coverage; no entropy or mixture restriction.
3. **Scalar + residual**: same exact ranking, normalized candidate entropy across every eligible row, and bounded 2-component mixture diagnostic. The diagnostic enumerates distinct candidate pairs from union of at most 8 method-ranked +8 scalar-ranked candidates (≤16 candidates, ≤120 pairs), compares geometry on common known facets, excludes nearly coincident pair basis, solves one scalar alpha inside [.2,.8], and assesses residual improvement vs singletons on identical coverage. No mixed vector written as a fact; returned pair IDs and alpha are ambiguity context only.
4. **Robust**: mean square-root per-facet geometry residual with explicit missing-facet penalty, downweight isolated outlier relative to squared loss; calibrated gate with score/margin/entropy/mixture. Numeric page condition ≤32 and residual ≤1e-8, direct complete source field parity; no nonlinear geometric authority.
5. **Bounded recurrent feedback**: iterate at most four sweeps; score-derived normalized candidate weights give expected facet residual, damp reliability weights, re-evaluate robust score, require two stable winner iterations or deny nonconvergence. All weights transient per query, no training or updates to Θ/M. Sharp wrong attractor remains possible: residual/candidate entropy/refusal gate still needed.

Candidate entropy is a normalized softmax-score dispersion with fixed temperature .04, not a posterior calibrated to real-world truth. Confidence is empirically gated by held risk testing, not probabilistic assurance. Exact ties always refuse even overly permissive Policy. Disabled policy if no calibration fit. Condition and residual numbers only attest numerical reconstruction of bound pages; small numeric error cannot certify semantics. All ranked source proof pins verified relative current actual source; a geometry match is never a new evidence witness.

`hkb.uncertainty_read.v1` read frame exposes separate optional independently current actual `source_fact` from caller's existing typed packet+Frame (verified with body.current; not from inferred identity and never used in scores), proposal only, bounded candidate evidence/proof list, score/margin, pair alternatives+residual, numeric condition/residual, iteration count, recurrence stability/agreement, normalized entropy, calibrated policy, refusal. `source_authority=false`, `execution_permitted=false`. If independent fact packet omitted or not current observed, factual lane empty. This experimental interface neither authenticates external query witnesses nor confers permission and must not activate runtime.

## Frozen protocol

See PREREG.md and LOCK_CODE.sha256. Fit grid chosen entirely on train/calibration; stated target empirical risk≤2% on both, minimum 32 accepted, maximize calibration correct coverage, then conservative ties. Primary lock SHA256 `d051fd8778b4298b1839e3351442765e0f6280645fbd9ea9aee8e301776bbd75`; secondary curve lock `f4f8810974cfddb823bacf5887921c82f550de9fdb551b04c74bf82b4e2ca4b1` contains raw train/calibration checksums. Held runner checks code/policy/data hashes before any held fixture construction. Initial training-only development restarted before held to include convergence and complete-source verification. Explicit enabled flag added before held (no qualifying primary policy was disabled). No held threshold changes.

### Train and calibration at primary locked target
| Policy | Train correct / accepted | Calibration correct / accepted | Calibration empirical risk |
|---|---:|---:|---:|
| scalar calibrated |380/386|366/368|0.54%|
| scalar+residual |422/428|394/400|1.50%|
| robust |450/456|434/440|1.36%|
| recurrent |448/454|428/434|1.38%|

### **Independent held risk-coverage**

744 cases, 528 positive. A wrong accepted positive or accepted negative both count as error. Correct positive coverage = correct/528. Empirical risk = wrong/accepted.

| Policy | Accepted | Correct | Wrong | Empirical risk | Positive coverage |
|---|---:|---:|---:|---:|---:|
| current exact scalar default |534|426|108|20.22%|80.68%|
| calibrated scalar |376|372|4|1.06%|70.45%|
| scalar+residual |410|402|8|1.95%|76.14%|
| robust |436|430|6|1.38%|81.44%|
| bounded recurrent |434|430|4|0.92%|81.44%|

At primary operating point recurrent best empirical risk while same correct coverage as robust; substantially better positive coverage than calibrated scalar (+58 correct) at same four errors. Compared to fixed exact baseline, wrong proposals 108→4 while 426→430 correct. Across independent held seeds recurrent risk 1.33%,0%,1.43%; robust 2.67%,0%,1.41%; calibrated scalar 0%,0%,3.125%; scalar+residual 2.94%,1.43%,1.49%. Width repeats are correlated, so counts not iid. Descriptive 95% Wilson upper for recurrent over pooled rows is 2.35% and for robust 2.97%; no claim of true risk≤2% or calibrated deployment guarantee.

### Held by source condition: number correct on positive, false accepts on negative

| case | count | current scalar | calibrated scalar | scalar+residual | robust | recurrent |
|---|---:|---:|---:|---:|---:|---:|
| small |120|96|96|96|108|108|
| noisy |120|96|94|98|104|102|
| outlier |120|90|38|62|68|70|
| missing |120|96|96|98|102|102|
| reverse_valid |48|48|48|48|48|48|
| mixed (negative) |48|36|4|4|4|4|
| wrong_context (negative) |48|24|0|2|2|0|
| wrong_direction (negative) |48|24|0|2|0|0|
| unknown (negative) |48|22|0|0|0|0|
| duplicate (negative) |12|0|0|0|0|0|
| conflict (negative) |12|2|0|0|0|0|

No accepted positive had incorrect winner in calibrated methods in this held panel. False accepts all on negative mixtures/context/direction. The 4 recurrent mixed mistakes are **two independent scenarios repeated at both widths**, so not four independent failures. They have mixture residual improvements ~.0147 and .0146, just below the prelocked .015 absolute gain cutoff. Postheld observation only; do not lower cutoff on this held set. A future independent experiment should preregister calibrated relative residual improvement (e.g. gain relative to best singleton residual) with condition/coverage guards and exact duplicate refusal, then recalibrate using new disjoint sources. Current mixture fit is bounded shortlist, not proof of global ambiguity completeness.

### Secondary locked risk-coverage curve

These extra policies were calibrated at target empirical 0%,5%,10% before held. Values are held correct/accepted and held error risk.

| calibration risk target | scalar calibrated | scalar+residual | robust | recurrent |
|---:|---:|---:|---:|---:|
|0%|312/312,0%|372/372,0%|346/346,0%|344/344,0%|
|5%|388/396,2.02%|426/444,4.05%|446/462,3.46%|468/480,2.50%|
|10%|400/414,3.38%|446/476,6.30%|498/540,7.78%|498/530,6.04%|

If selecting conservative research reference, the prelocked strict zero-error curve **scalar + residual** had highest verified zero-error coverage (372/528=70.45%) in this held sample, with cheaper single-pass method. Recurrent offers stronger high-coverage tradeoff at primary target but still misses mixed negatives. Neither admitted to runtime. No method is universally dominant.

### Numeric and cost boundaries

Across 744 held, selected page condition max 12.973, numeric reconstruction residual max 4.27e-15. Recurrent 743/744 stabilized (one explicit refusal), 724 stopped after 2 iterations,15 after 3,5 reached 4; 19 winner disagreements with robust. Tiny numerical residual supports trusted page recovery but does not detect semantic wrong/context mixtures. Median per-cue feature compute after batch-local complete-source bank: scalar residual 2.66ms, robust2.63ms, recurrent2.72ms. Existing exact content_scalar end-to-end single query median33.00ms; these measurements are not equal lifecycle costs (batch bank prebuilt, additional retained query-local fields, full source completeness qualification). Full fixture builds (including actual source writes, M and banks) 250–613ms; scalar geometry build separately19–60ms. No HKB speed/memory superiority claim.

## Reproduction and deliverables

8/8 focused tests passed. No remote writes. Gzip raw panels are deterministic compressed copies of exact train.json/cal.json/held.json; DATA_SHA256 pins original and compressed bytes. To inspect, decompress with `gzip -dc train.json.gz > train.json`, etc. Reproduce from folder with actual HKB repo root in PYTHONPATH and one BLAS thread:

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/path/to/lane1beta
python -m unittest -q
python calibrate.py
python sensitivity.py
python hold.py
```

A fresh run may produce different timing hashes because raw timing measurements included in serialized data. The held runner validates freshly locked hashes; existing locked artifacts retain exact checksums. Candidate policies and deterministic score outcomes should agree given same source code/numerics; time distributions vary. Code manifest locked before held and posthoc.json contains only later error localization; no threshold changes. Research-only opt-in conservative uncertainty frame; before native evaluation require independently verified query/source authority, actual linguistic perturbations, real native physiology/EOS and old-memory retention.
