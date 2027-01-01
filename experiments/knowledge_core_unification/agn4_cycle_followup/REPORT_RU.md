# AGN-4B — physical recurrence, active calibration, scale and causal qualification

**Bounded cycle:** 02.01.2027, 00:25–01:25 EET. Continuation of AGN-4A, commit `ca2dc85206a68d9610eb580d91bbc332113b86fe` in `multidimensional`. [Core evidence and mechanisms](../agn4_local_causal/REPORT_RU.md). Native `ziwago/` remains unchanged, only experimental opt-in code and aggregate receipts. No HKB integration, SLL/decoder, phase protection, ASAP, multipass MESH modification or main edits. Real CPU native ticks, no CUDA/Colab claim (encrypted OAuth handoff pending). No language/EOS or learned semantic correctness claimed. The following studies are distinct: physical reachability, actual source-specific events, native recurrent propagation, training of local shadow parameters, and pure arithmetic prediction.

## 1. Native recurrent propagation — causal MESH trace

Core checkpoint reproduced 9/11 equal-count paired event swaps (6 selected owners, explicitly post-hoc) and 9/9 bit-exact swaps of actual MESH population pattern. New experiment asks what persists when **only the first input receives the AGN orientation and the next eight inputs are ordinary identical native presentations**. No additional read passes of the same input; `disabled` path preserves native stock dynamics. 1933 actual integrated physical ticks for all 4 role pairs ×8 counterfactual arms per selected phase/owner, complete rollback and native cortical/MESH connection weights unchanged. Actual authoritative `ZoneEventFrame.mesh_activity`, winner and final source, no SLL use.

| Offset in ordinary continuation | Distinct real zone spike patterns /9 | Distinct actual MESH /9 | Median normalized MESH distance | Max distance | Exact cross-role MESH replay /9 |
|---|---:|---:|---:|---:|---:|
|0|9|9|.07349|.12592|9|
|1|1|9|.06276|.11271|8|
|2|0|9|.05417|.09760|8|
|4|0|9|.000317|.07224|6|
|6|1|9|.000208|.29269|7|
|8|0|**9**|.000151|.19777|**7**|

In every offset, 9/9 bidirectional swapped-source trajectories remain nearer the opposite original role than the unswapped role; at offset8 typed/sham normalized differences ≤1.29e−7. Small-owner evidence largely decays; larger 4×64 owner retains a substantial trajectory difference and generates one new spike difference at offset6. These are selected causal diagnostics, not general held efficacy.

**Recurrence mediation:** 637 additional real physical ticks reproduce native inputs, and 648 separate detached native MESH component steps replicate returned activity/final-source bit-exact. Replace only B's *previous* MESH population state by A's immediately before the same actual B spike/chemistry inputs in an isolated component copy (never modify live MESH). In the nine qualified pairs, at offset1 8/9 counterfactual MESH outputs become exactly equal, at offset2 max normalized distance falls .09760→3.60e−8; at offset8 median .000151→2.92e−8 and max .19777→9.58e−5, all9 reduced. At offset6 a new real cortical event survives recurrence equalization (max≈.294), so distinct mechanisms: stored recurrent population trace and new physiology-driven innovation. This establishes that ordinary native MESH dynamics can carry the conserved source-specific event identity across time. It does NOT prove language or knowledge retention; MESH connection weights/code unchanged.

## 2. Informative calibration instead of blind phase sampling

Core fitted local susceptibility gate rejected every CAL because the original CAL grid had essentially no informative events. `active_calibration.py` chooses the same K=8 clock positions from a fresh fixed grid via **optimistic reachability computed from one FIT-source typed probe only**; no CAL/HELD event feedback used to select phases. New CAL and HELD combinations use disjoint ID families from FIT, different candidate clock grids. Compare random/uniform/active with equal read budget (8 phases per owner, four role pairs, four owners); shared probes and union actual tests counted once, no inflated repeated physical work. 10644 real integrated ticks.

| Selected CAL phases | Reachable cells (FIT probe) | Actual fitted role differences /128 | Matched sham |
|---|---:|---:|---:|
|Uniform|19|9|1|
|Random|8|5|0|
|Reachability active|63|**33**|3|

| Selected HELD phases | Actual fixed /128 | Actual fitted /128 | Actual analytic /128 | Equal-count analytic | Analytic sham |
|---|---:|---:|---:|---:|---:|
|Uniform|10|16|18|1|5|
|Random|12|17|19|2|4|
|Reachability active|24|44|**50**|**6**|10|

Active CAL now admits nonzero fitted λ on one independent owner (18367, local zone1 λ=.5); other three correctly abstain. Active-gated held30/128 vs fixed24/128, sham5; no equal-count gain in gated group. This supports a better **experimental acquisition schedule** and confirms physiological sensitivity matters. Not an online phase selector / no extra inference pass. No automatic policy promotion, and the active probe itself costs a real tick in this study.

## 3. Probe-free antecedent forecast of useful physical states

`forecast_probe.py` records only aggregate current physiological state before a tick and past ordinary stock measurements. Reachability of future FIT-source probe is an offline training label, not a feature. `forecast_fit.py` learns one small ridge predictor with leave-one-owner-out hyperparameter selection on four independent owners 18561/63/67/71. Model frozen; new owners18573/79 and independent source charts tested. Equal K=8 windows per owner. The forecast does not query held probe output to choose its phases, verified by unit test; oracle comparator uses diagnostic FIT probe only. All physical probe/union work counted; hypothetical omitted FIT probes are not claimed as executed savings. 

| Selector | Optimistic reachable cells on 16 selected states | Actual HELD analytic role differences /64 | Equal count | Analytic sham |
|---|---:|---:|---:|---:|
|Uniform|1|1|0|0|
|Random|8|8|0|0|
|Time-only fit|10|8|1|3|
|Past reachability alone|25|22|1|8|
|**Frozen physiological predictor**|**43**|**32**|**3**|7|
|Oracle FIT diagnostic probe|53|40|3|13|

Forecast delivers 80% of oracle event differences at equal evaluation budget, 4× random, and can avoid the additional 122 real same-state FIT probe ticks (61 per held owner) in a future experimental scheduling run; not a measured runtime latency/energy benefit. The full qualification did execute the probes for comparison. Strong limit: direct model transfer from 2×32 to two 4×64 owners gives 140 reachable cells vs oracle437, previous reachability heuristic241, random142; simple size normalization improves to197 but still below past-only. Model needs scale-aware recalibration before transfer. No actual new held event claim for this shape-probe-only ablation. The predictor is independent of target tokens and not an inference decoder.

## 4. Physical history schedule and global count coordination

Natural history experiment: four new owners, 32 or96 **identical ordered FIT exposures** plus same number of native `token_event=False` zero-input ticks, same total clock and sensory dose, early-massed vs alternating vs late-massed. Actual no-token ticks still execute native physiology, not idealized rest. 4416 physical ticks. At 32 exposures the count-neutral reachability upper bound is 0/16,0/16,1/16 across orders; no role events. At 96 exposures early-mass4/16 reachable, alternating11/16, late-mass8/16. Actual fixed role pairs4/16,1/16,2/16 respectively (sham1/16,0,0). Local exact count gates all zero. History changes opportunity but no universal preferred schedule; no forced phase or extra read passes.

`global_count_plan.py` + `global_scan.py`: local exact count conservation was too strict because a count change in one zone can be compensated by another. Dynamic program combines allowed angle/count options of active zones, maximizing total angle subject to **global** count deltas 0 for candidate and matched-angle sham, while conserving each zone's individual g_tree sum/L2. At present native columns execute sequentially, so this is strictly an offline two-stage diagnostic: collect same-state actual typed pre-tree inputs in a dedicated fork, compute the plan, execute one actual candidate tick; fail closed if any current source, exact original g_tree, predicted baseline margin or option contract changes. No runtime one-pass claim until a native pre-soma staging interface exists. Unit test DP vs exhaustive best for 64 arbitrary small worlds.

| Shape | Fixed role pairs | Local count ladder | Global count plan | Equal-count local/global | Global matched-angle sham |
|---|---:|---:|---:|---:|---:|
|2×32, 4 seeds, /192|16|3|3|3 / 3|2|
|4×64, 2 seeds, /96|13|3|**5**|2 / **4**|2|

Global predicted total matched actual total every accepted read; local per-zone conservation maintained. Only modest additional effect at larger size, no universal superiority. It is an engineering direction to qualify, not default wiring.

## 5. Real scale, including full 4096-cell topology

Native physical 8×128 (1024 cells), two independent owners each deterministic and with actual stochastic soma. Full 8×512 (4096 cells, native top-k routing) two further fresh stochastic owners; bounded three history anchors 1/34/144, no trained receiver. No analytic forecasting on unknown stochastic OU realization.

| Shape / condition | Typed | Aligned θ=.60 | Matched-angle sham | Equal count aligned / sham |
|---|---:|---:|---:|---:|
|8×128 deterministic /48|2|**19**|7|2/0|
|8×128 stochastic /48|1|**13**|7|2/0|
|8×512 stochastic /24|3|**7**|3|1/0|

Full-size stochastic 576 actual native integrated ticks (two bounded campaigns); no checkpoint, fake spike or modified native threshold. Small samples and stronger sham differences under scale/noise: not proof of broad native semantic capability. At full stochastic size, total held spikes typed5311 / aligned60 5308 / sham60 5337; mean normalized load .979815 / .979518 / .982469 respectively. This is not hardware joules. Still important: causal source-conditioned contrast is not restricted to the tiny 2×32 fixture.

Paired deterministic control at the same two 8×512 owners/phase anchors, exact source table, direct cue and native physical W hashes matched: another 576 actual native ticks, typed3/24, aligned .35=9/24 vs sham0, .60=10/24 vs sham7 (equal-count 1 vs3). Stochastic and deterministic configurations are separate ablations with the same physical topology. Nonuniform gains and the strong sham on larger map require more independent source/owner qualification; no blanket claim.

## 6. Six-way actual role capacity vs source-independent decoding

Three new owners: 2×32 seeds18591/18593 and 4×64 seed18599; 7 fixed clock positions, 6 permutations of each of two triples per FIT/CAL/HELD identity cohort. Exact same direct cue per triple, strict actual contact-dose comparators, one actual physical tick. 4380 verified physical ticks (failed initial JSON serialization attempt excluded, corrected full rerun). In 42 HELD groups/630 possible permutation pairs, all 630 dose-matched: typed0 distinctions, fixed55 (7 equal-count), fixed sham0; analytic susceptibility **101/630 actual spike distinctions**, 24 equal-count, matched analytic sham17/630 (0 equal-count). Native MESH preserves 96/630 differences, 24 equal-count. At seed18591 prefix1 held triple16/17/18, all **6/6 distinct actual spike patterns and 6/6 MESH patterns**, all 15/15 matched and distinct, two pairs equal-count; typed only one and matched-angle sham no comparable gain. This is physical distinguishability of all six orders for a selected natural working point, not six orthogonal continuous axes or six known autonomous semantic roles. Fundamental 64→7 pre-somatic projection still applies.

External diagnostic six-class source-disjoint centered centroid over actual MESH patterns (not decoder or runtime): analytic 11 correct of54 covered /252 assigned, label-shuffled sham 8/52 covered, near chance among covered; fixed8/36 vs7/36 sham. Thus despite local six-way distinguishability, stable cross-identity general role decoding is not demonstrated. Negative retained; do not infer semantic mastery.

## 7. Forecast-guided local shadow affinity acquisition

Tested whether informative prior states improve actual local plasticity rather than simply yield more visible events. On two independent forecast-test owners, active vs uniform 8 preselected FIT phases, same number of FIT reads and gradient steps; actual history work counted separately. Original A→B protected soft-event objective unchanged, both final maps matched down to common per-zone Frobenius norm; independent parameter-permutation controls with same budgets. Actual source-disjoint HELD64 pairs: fixed7 (1 equal-count), active7 (2 equal-count), uniform7 (1), active permutation sham7 (2), uniform sham8 (1). CAL active8 (2) vs uniform6 (0), active sham9 (0). 3120 real integrated ticks. More informative training states did **not** make this local shadow affinity update superior to parameter sham; do not enable. Need better causal credit based on persistent observed role-specific events, not just predicted soft separation.

## 8. Cross-context physical role identity (fresh owners)

Final two owners18621/18623, same two entities A/B in first two logical roles, four independently varied third-role/context identities per pair, six fixed clock positions. Within each swap direct sensory cue, clock, contact dose and physical state exactly matched; between contexts direct cue changes as intended. 1360 verified actual integrated ticks. Fixed5/96 role-event differences (2 equal count) vs sham1/96, analytic **11/96 (4 equal count)** vs analytic sham0/96, typed0/96. On the 8 cross-context comparisons where both analytic role-event difference vectors were nonzero, mean signed neuron-pattern cosine .765 (7 positive, one zero, no negative). **All three comparisons between two count-neutral context swaps have identical signed spike difference direction (cosine 1.0)**; actual MESH normalized difference alignment mean .730 (7 positive, one negative). Fixed had six nonzero context alignment comparisons, mean .648, and one equal-count cosine .707. This is a more meaningful limited invariance than arbitrary discriminability: the same directional role effect survives changed third-role context in specific physiological states. Still sparse and only two owners, no general semantic classifier, no autonomous role inference. Do not equate this evidence with full knowledge acquisition.

## Evidence and reproduction

**AGN-4B 39,594 verified real integrated CPU ticks**, plus AGN-4A 36,412 = **76,006** actual physical ticks across the cycle, including all common histories, exact paired counterfactual forks and real test calls; not a count of consecutive training steps. Separate 648 detached native MESH component replay steps; batched predictor and gradient arithmetic not counted as physical ticks. 10/10 core +6/6 followup focused regressions pass. Independent clean reproduction found and corrected the ambiguous AGN-3/AGN-4A `aggregate.py` import order; all receipt aggregates and manifests verified again. Failed/quick initialization trials excluded. Ask to Test #22 remains open, 91 comments, no new request at the final check. No GPU runtime was allocated without completed OAuth. Main and native tree unchanged.

Core code and tests in `../agn4_local_causal/`. Followup source includes all standalone experiments, compact aggregate receipts, forecast model coefficients (derived only from synthetic FIT probe data, not native weights) and deterministic recurrence/component verifier. No raw physiological arrays or private checkpoint/auth material in publication. All data needed to recompute result aggregates, plus code to rerun actual native campaigns. Native physical state digests, clocks, actual contact doses, source IDs, event/mesh outcome metrics and failure cases recorded. The atlas initial output serialization failure was fixed and rerun; the incomplete initial attempt does not count in verified ticks. Scope unchanged: no HKB / main / runtime default edits, no trained language/EOS claim.

From the exact current checkout:

```bash
P=experiments/knowledge_core_unification
Q=$P/agn4_cycle_followup
WORK=$(mktemp -d)
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$P/agn2_contact_conditioned/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$P/agn2_contact_conditioned/agn2_native/"*.py "$WORK/agn2_native/"
export PYTHONPATH="$PWD:$WORK:$PWD/$P/agn4_local_causal:$PWD/$P/agn3_phase_contrast:$PWD/$Q"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s "$Q" -p 'test_*.py' -v
python "$Q/aggregate_followup.py" "$Q/receipts/"*.json.xz --output "$WORK/followup.json"
xz -dc "$Q/FOLLOWUP_AGGREGATE.json.xz" | cmp - "$WORK/followup.json"
# Native examples, same seed/phase as receipts
python "$Q/mesh_trajectory.py" --seed 18311 --phase 1 --method fixed --output "$WORK/trajectory.json"
python "$Q/mesh_counterfactual.py" --seed 18403 --phase 200 --columns 4 --neurons 64 --method fixed --output "$WORK/mediation.json"
python "$Q/global_scan.py" --seed 18581 --columns 4 --neurons 64 --output "$WORK/global.json"
python "$Q/fullsize_scan.py" --seed 18611 --stochastic 1 --output "$WORK/fullsize.json"
python "$Q/permutation_atlas.py" --seed 18591 --output "$WORK/atlas.json"
python "$Q/context_alignment.py" --seed 18621 --output "$WORK/context.json"
xz -dc "$P/agn4_local_causal/receipts/learned_18367.json.xz" > "$WORK/fit.json"
python "$Q/active_calibration.py" --seed 18367 --fit-file "$WORK/fit.json" --output "$WORK/active.json"
for s in 18561 18563 18567 18571 18573 18579; do xz -dc "$Q/receipts/forecast_$s.json.xz" > "$WORK/forecast_$s.json"; done
python "$Q/forecast_fit.py" "$WORK/forecast_18561.json" "$WORK/forecast_18563.json" "$WORK/forecast_18567.json" "$WORK/forecast_18571.json" --output "$WORK/FORECAST_MODEL.json"
cmp "$Q/FORECAST_MODEL.json" "$WORK/FORECAST_MODEL.json"
python "$Q/forecast_eval.py" --seed 18573 --model "$WORK/FORECAST_MODEL.json" --probe "$WORK/forecast_18573.json" --output "$WORK/forecast_eval.json"
python "$Q/active_plasticity.py" --seed 18573 --model "$WORK/FORECAST_MODEL.json" --probe "$WORK/forecast_18573.json" --output "$WORK/aplastic.json"
(cd "$Q" && sha256sum -c SHA256SUMS)
```

**Decision:** qualified causal physical readout evidence including recurrent MESH identity and scale; active calibration is a practical test-efficiency improvement. Do not equate role IDs with semantic understanding. Local learned map and exact count constraints remain research candidates; no automatic enable. Prioritize scale-aware natural susceptibility, source-independent local physical credit and a staged native pre-soma interface, then test on fully trained receiver without modifying independent SLL/HKB work.
