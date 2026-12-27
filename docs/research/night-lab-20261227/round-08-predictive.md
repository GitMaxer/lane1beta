# Night Lab round 08 — isolate FO actuation from branch-local SON reflection

Exact baseline: b8313049d89285f1c2289bab0896d6671bea8397. **E4/I5/C1/R0 = 17**: independently observed native tiny CPU causal intervention, high value to avoid optimizing disconnected objectives, low experiment cost, no living change. No G3, GPU, actual training, production/trainer edit, inference logits/mask change or release claim.

[Probe](../../../tools/probes/nightlab_round08_predictive.py), [full evidence](round-08-predictive-evidence.json), SHA256 81e965e857ddba849b17f02a6114469069ff789f56608e5b1c4e7d2cbb39b2db, [regression tests](../../../tests/test_nightlab_round08_predictive.py).

Reproduce from repository root:

    PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round08_predictive.py --output /tmp/round08.json
    PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_round08_predictive.py tests/test_native_generation_protocol_seam.py tests/test_wave37_sequence_and_eos.py

## 1. Identification: two existing calls, four same-owner arms

Round07 co-varied punctuation FO commit and SON observation, causing real native score changes. That did not identify which method generated the change. Here an actual unmodified public greedy run pins the same true prepared state at native beam entry (after actual query prefill, threshold-release and SON reset, physical tick2). Round05 tiny native Flat Cortex3×128 and actual CoincidenceLanguageLoop initial 32-column untrained projector; seed19/c_m=.1 and seed73/c_m=1 remain separate disposable owners, not transfer claims. Four prescribed common content IDs [7,2,3,4], actual ID7 ".". Six physical ticks per token, actual full unmasked decoder logits. Prescribed token histories are **off-policy observation** (not gold injected into model output); all arms consume only genuine eventful distributions, stop on event absence, mark any raw EOS winner that would stop free generation. All arms evaluation context and learn=False.

| Arm | Native FO phrase marker method | Native SON observe-and-reflect step |
|---|---|---|
| 00 | omitted | omitted |
| 10 | called | omitted |
| 01 | omitted | called |
| 11 | called | called |

SON receives the truthful punctuation boolean for the **same prescribed token**, regardless of whether FO is omitted; no false punctuation/control confound. The FO and SON calls use the native current output's exact rates/errors/gates and actual token vector. No replacement of SNN physics, no direct voltage/weights edits, no synthetic event generation.

A read-only FO observer calls the actual native ThalamusFO.step, returns genuine relay output untouched, and captures input/output, real marker, physical tick IDs and T-type h_T. Independent FP64 oracle from pre-state, actual vigilance, prior silence duration, h_T, existing TRN gate and tonic/burst formula verifies each of **192 actual FO steps**; maximum L2 relay oracle error 1.93e-8, h_T error 5.83e-9. Actual FO tick IDs agree with captured physical frames. Whole-arm 00/11 independent uninstrumented R07 none/full replay has exact physical/read/score/SON/end-state receipt **and full arm-end owner SHA** equality. Actual public greedy observer also verified exact uninstrumented result and runtime by R07 capture mechanism. Each replay restores exact prepared anchor, then restores exact original owner SHA. **416 measured actual physical ticks** total (208 each including two actual greedy passes, four factorial arms and two independent reference replays).

Factorial contrasts for a measured numeric output Y:

    FO|SON=0 = Y10−Y00;  FO|SON=1 = Y11−Y01
    SON|FO=0 = Y01−Y00;  SON|FO=1 = Y11−Y10
    Interaction = (Y11−Y01)−(Y10−Y00)
                = (Y11−Y10)−(Y01−Y00).

Take L2 only **after vector contrasts** in FP64, rather than subtracting norms. Discrete source labels treated categorically (counts of changed final sources), not arithmetically subtracted as physical amplitudes. Preserve each output's own units.

## 2. FO is actually actuating native physical readout

In both FO-on arms exactly **one** marker is asserted at position0 after the prescribed punctuation and consumed on the next real physical tick9 at position1. FO-off arms have zero markers; every later nonpunctuation is identical in terms of intended text. The genuine burst/relay changes on the six-tick window and its subsequent physical consequences:

| First continuation numeric effect (FO on vs off, same SON condition) | Seed19 | Seed73 |
|---|---:|---:|
| Actual FO relay L2 (6 ticks) | .197442 | .180004 |
| Actual T-type h_T L2 (6 ticks) | .392512 | .392512 |
| Actual FF afferents L2 | .279225 | .254565 |
| Route gate L2 | .00591556 | .01905973 |
| Actual Mesh amplitude L2 | .0584440 | .000198224 |
| Changed spike cells | 0 | 0 |
| Changed final source identities | 1 | 0 |
| End somatic voltage vector L2 mV | .0340276 | 1.778620 |
| End apical voltage vector L2 mV | .0733861 | .0874337 |
| End ALIF theta L2 | .00949484 | .158219 |
| End zonal ATP L2 | 9.741e-7 | 2.113e-5 |
| End zonal ADO L2 | 1.922e-6 | 4.187e-5 |
| Actual raw decoder score L2 | .00878343 | .00000178569 |

No observed raw argmax changes in these specific four windows (same strong initialized projector direction can dominate). Seed73 exhibits a substantial physical relay/voltage response while the raw output delta is near FP32 noise scale. Physical actuation must not be equated to useful language. FO marker is one-shot, but physical downstream state retains a response: h_T window delta .392512→.182284→.0846534, seed19 score delta .00878343→.00363285→.00245857. Subsequent FO relay output difference falls to roundoff on these windows while retained native states still differ. The T-type trace and downstream response may persist without a repeated external marker.

## 3. SON branch reservoir update is real, but its physical outgoing response is not observed here

SON-only (01 vs 00) and SON with FO (11 vs 10) show **bitwise equality** of actual FO input/output/h_T, cortical FF, route, spike rasters, Mesh/final sources, decoder read/features/raw logits and measured somatic/apical/theta/ATP/ADO at all four observed positions of both anchors. The entire vector-valued interaction in these physical and language channels is also exactly zero. This is measured in genuine eventful complete native paths, not a null obtained by suppressing cortical events or omitting the actual SON call.

The resident SON branch state changes strongly. Immediately after the first real observation, SON-on minus SON-off gives v_son vector L2 .920256 / .827913, r_son .690401 / .444957, and running_thought_vec .270618 / .270618. SON-on integrates exactly four branch observations, SON-off zero. Returned native first verdicts include nontrivial TRN modulation values and temperature (seed19 [0.679708,0.825315,1.494977], .7402; seed73 [1.177555,.645962,1.176483], .6930). This is not a physically zero SON calculation.

There is a detectable **one-way interaction into SON state** after the FO-generated physical change. At position1 post-commit SON membrane interaction L2 .000484561 / .001661681 and SON firing interaction .000344825 / .001265672; at onset both are exactly zero before the FO marker reaches physics. SON reservoir consumes altered native cortical observations. The physical response to SON update remains exactly zero in these same tested arms, so do not infer reciprocal actuation from this internal interaction. This refines Round07's co-varied finding: the punctuation score effect was attributable to the FO branch in these fixtures, not to the SON branch observation.

## 4. Static consumer audit and precise scope

At this exact baseline, ziwago/organism/flat.py native _synthesize_neural_beam_search calls FO and SON for a non-EOS child and retains only verdict.son_free_energy_F in the branch record. Native beam ranking is normalized raw log-probability, not this field. SON verdict's returned optimal_readout_temperature and trn_column_gain_modulation are defined/computed in ziwago/cortex/son_reflection.py; a source-wide search finds no consumer of either in the production native language control path. VTE arbitration computes its own score from candidate trajectory alignment/coherence/conflict; no claim that all VTE behavior is tested here.

**SON branch reservoir is not synonymous with the broader SON-hosted workspace/meta/AST architecture.** IntegratedOrganism.tick invokes actual SON-owned GW competition, MetaHead and AST; its broadcast, confidence and configured AST/TRN path remain intact in all arms. The existing SON branch observe method uses the integrated reflection if present rather than recomputing workspace/meta. Therefore the experimentally silent outgoing branch-state effect is narrow: removing or changing the entire SON subsystem, or declaring SON universally irrelevant, is unwarranted. End owner SHA differs between SON-on/off because resident state and diagnostics genuinely change, even when decoder/physical outputs match.

## 5. Implication for innovation/trainer methodology

Do not optimize a returned SON control proposal as though it were already a live actuator. Before a future exact-G3 training direction touches SON, require a **producer→consumer physical receipt**, distinct branch-local versus integrated GW/meta/AST effects, positive actuator exposure, bounded gain and next-tick temporal ordering with the same original owner/seed. If a candidate control is intentionally introduced in future opt-in research, distinguish FO marker, SON state, and exact consumer signal in a separate factorial, verify true native effect, no altered inference scores/teacher answer leakage, preserved retention and chemistry corridors, and compare off/identity controls. These results identify a high-value research question about control observability, not authorization to wire an unused temperature/TRN verdict into production or to delete SON. Native default physics remains unchanged.

Final selected regression gate: **28 passed** (41.47 s), including both independent actual same-owner factorial anchors, separate algebraic interaction oracle, prior native generation seam and EOS/sequence contracts. Only research probe, tests and evidence added.
