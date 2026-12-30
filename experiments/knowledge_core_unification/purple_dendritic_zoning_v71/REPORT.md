# Purple P71 — seven typed dendritic zones and source/context gating

**Actual native DendriticTree.step component experiment with reconstructed source-only typed lanes. No whole organism, no trained owner, no runtime/default edit; release=false.**

## Native mechanism vs proposed zoning

Current [DendriticTree](https://github.com/GitMaxer/lane1beta/blob/f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8/ziwago/core/dendrite.py) exact source SHA256 2ef59005ca505b76a4092f927aa0299fb65716b833dfe2ff4eadfdfbae281523. Common pin f8f9b593, runtime unchanged from 4b3c39f0. It has K=7 shared branch channels, random assignment mask over D afferents, branch weights, lower-triangular tanh/cascade, shared voltage dynamics, per-neuron alpha and apical thresholds, local plateau/Mg nonlinearities, somatic sum with saturating tanh output. It is not seven sequential semantic layers. Actual [CorticalColumn](https://github.com/GitMaxer/lane1beta/blob/f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8/ziwago/cortex/column.py) invokes dendrite.step with actual x_ff and pyr_s/v_a and adds the result to AMPA conductance; P71 does **not** substitute a cortical spike or claim biological fidelity.

Distinct from [Wave35 historical branch-credit](https://github.com/GitMaxer/lane1beta/blob/f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8/docs/archive/WAVE35_HISTORICAL_CREDIT_20261227.md) (immutable branch activity/plateau/SST per tick for later teaching) and [Wave39 precision and shared-voltage invariant](https://github.com/GitMaxer/lane1beta/blob/f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8/docs/archive/WAVE39_DENDRITIC_PRECISION_AND_REDUCED_STATE.md) (master FP32, cache/clock correctness and equal-row voltage proof), and [HMCE wave3](https://github.com/GitMaxer/lane1beta/blob/f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8/experiments/knowledge_core_unification/hmce/wave3/native_dendritic.py) (typed threshold profile and attempted native acquired behavior). P71 isolates structural mask topology and source-only encoded lanes, not historical credit, precision, or typed threshold profile training.

## Fixed controls and actual source stimulus provenance

Extracted 32 **actual source-only base vectors**, first archived occurrence of each A-color and B-symbol literal training source, from immutable V17f raw 6,873 records SHA685f9089409339fc0450bad766438380dd8ae7940dd399c349852065c314fde0 ([V17f donor](https://github.com/GitMaxer/lane1beta/blob/50f7642b8ca8b684d7ec0fff5fd993620686b342/experiments/knowledge_core_unification/blue_hmce_engineering/V17F_READ_PHASE_LOCALIZATION_RU.md)). Exact source, occurrence, raw hash, supplied ordered participant IDs, requested role, attribute type and actual initial BPE context token (Dawn/Night) verified; source_only=true, output_authority=false, no foreign fallback, raw FP32 base SHA. No target, response or teacher fields in source panel. The A/B attribute distinction is confounded with earlier/later actual source history; not a controlled biological attribute intervention.

Constructed source-only D=64 component stimulus with seven contiguous lanes: fixed projection of observed base vector, first ordered reference, second ordered reference, requested role, attribute kind, unordered pair, and observed wrapper context token. Categorical lanes fixed SHA-sign codes, no fitted output map; explicit supplied source grammar, not learned typization. Normalize to original base64 vector norm. Lane widths equal the random native branch fan-in counts for each seed. This compressed representation does not preserve all original base-vector dimensions and is **not observed CorticalColumn x_ff**. It is a fixed component stimulus designed to test whether typed branch allocation preserves discriminability.

D64, K7, N64 component owner, six predefined initializations (19,37,71,103,157,251). Four layouts: stock_raw existing native mask on actual base source vector (descriptive; encoding differs); **stock_typed** same native random mask and identical constructed typed vector; typed aligned mask; deranged typed mask with no coordinate assigned to its intended branch. Within seed, matched typed layouts keep identical inputs, exact branch fan-in and per-branch active weight multiset/order, same weight norm, alpha, cascade, apical gate weights and dt. Remapping is on new disposable component only, not a trained owner.

Three apical modes: neutral −70mV; source_context (balanced ±15mV around −70 using visible requested role + context), common_sham same balance/mean/norm independent of source. Same native apical gate weights. No bAP input (previous soma spikes fixed zero); no learning call. Prescribed input gains1 (same actual base norm),4 and8 (synthetic high-gain stress, not natural native afferent amplitudes), 32 steps of dt1ms, snapshots4 and32. Exact native plateau receipt verified every step; actual branch voltage, plateau timers/on, branch drive and soma conductance hashes recorded. Prebranch/cascade are formula reconstruction from exact passed input/mask/weights, not additional observed x_ff telemetry. **216 trajectories, 6,912 actual batched DendriticTree calls, 221,184 component-source steps**, not whole-organism physical ticks. 16 matched source pairs per role/reversal/attribute/context factor, crossed design; wrapper changes here are same declared relation/filler roles with different surface/context, not proof all context differences are nuisance.

## Results — branch location does not automatically confer somatic competence

Mean across six seeds, primary input gain1 neutral apical, tick32, fraction of squared pair difference in intended branches:

| Factor | Random stock_typed prebranch | Typed prebranch | Random post-cascade | Typed post-cascade |
|---|---:|---:|---:|---:|
| Requested role (branch3) | .190 | .809 | .138 | .725 |
| Reversed order (branches1+2) | .184 | .997 | .179 | .912 |
| Attribute kind (branch4) | .217 | .839 | .217 | .798 |
| Wrapper context (branch6) | .085 | .750 | .100 | .690 |

This is intended localization by wiring, not a language outcome. The typed layout largely retains intended locality through cascade voltage and subsequent branch drive (role .713, reversal .891, attr .750, context .675), but concentration of difference can reduce total separation. Actual physical branch_v state, plateau/timers, activation and somatic conductance from native step are in compressed RESULTS.json.gz. Primary gain1 neutral never ignites plateau in matched typed masks.

Mean relative somatic conductance pair distances (L2 gap / sqrt(sum of squared norms), across matched pairs and six seeds); same constructed input vector, branch count and weights:

| Gain/time | Layout | Role | Reversal | Attribute | Wrapper context |
|---|---|---:|---:|---:|---:|
|1 /32 | stock_typed | .005929 | .007580 | .006926 | .004023 |
|1 /32 | typed | .004834 | .005429 | .006618 | .007832 |
|1 /32 | deranged | .003288 | .009151 | .004190 | .004595 |
|4 /32 stress | stock_typed | .02326 | .02510 | .03071 | .01685 |
|4 /32 stress | typed | .01473 | .01362 | .02694 | .03029 |
|8 /32 stress | stock_typed | .02294 | .03123 | .03886 | .01721 |
|8 /32 stress | typed | .00982 | .01403 | .04813 | .02806 |

At gain1, typed role and reversal distance lower than random stock_typed in 4/6 seeds; wrapper difference larger in 5/6. High gain8 typed role and reversal lower5/6; mean soma ≥7.99 saturation fraction .273 typed vs .185 random, with plateau fraction .170 vs .139. Locality and total representational distance can disagree. There is no general gain from artificially increasing stimulus amplitude. Even at gain1, soma conductance already near7 (out of8) and local distinctions compress; this observation does not isolate a unique nonlinear element as causal.

Source-only role/context apical vs balanced common sham yields modest extra role distance in typed masks: gain1 +.000269 mean (5/6 seeds), gain4 +.000396 (6/6), gain8 +.000339 (4/6), but doesn't rescue structural typed loss versus random and can also increase wrapper variation. Other factors mixed. Thus simple source-coded threshold modulation is not a robust semantic solution. It cannot be equated with biologically demonstrated neuromodulation.

## Decision and next falsification

Keep experimental. The actual component experiment argues against automatically assigning seven semantic zones or raising branch activity amplitude: layout cleanly localizes source factors before soma, but existing nonlinear mixed read and summation discard distinctions or amplify nuisance. First localize precisely the cascade vs local response vs alpha/soma stage under matched same-input and sham controls and independently held source conditions. If a candidate preserves factor distinctions at soma under authentic afferent input rather than merely the prebranch representation, next instrument actual native zone_afferents/x_ff, existing branch-credit tick receipts and source-owner lease. Test full native old exact retention and novel content + genuine learned EOS on independent held forms; compare actual physical dose and negative cases, no direct target/score injection. Never arbitrarily remap a trained branch mask based on this new initialized fixture.

## Reproduce

SOURCE_PANEL.json contains only 32 source-only raw base vectors and actual literal source witness IDs/hashes; no target or raw training score. Re-extraction from immutable V17f archive verifies full SHA and reproduces the same panel. Existing native repo and CPU torch on PYTHONPATH.

    python -B extract.py /path/to/V17f.raw.jsonl.gz --out SOURCE_PANEL.replay.json
    cmp SOURCE_PANEL.json SOURCE_PANEL.replay.json
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest -v test_zoning
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B zoning.py SOURCE_PANEL.json --out RESULTS.replay.json
    gzip -cd RESULTS.json.gz | cmp - RESULTS.replay.json
    python -B summarize.py RESULTS.replay.json --out SUMMARY.replay.json
    cmp SUMMARY.json SUMMARY.replay.json

4/4 tests, full source extraction and entire component RESULT and compact SUMMARY replay byte-identical. Full result raw gzip contains every run/snapshot/factor aggregate, exact physical stage hashes and first-source samples; no large raw donor archive copied. No external model or dataset, no biological fidelity claim, no efficacy or default.
