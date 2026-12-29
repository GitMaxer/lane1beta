# Wave 06 — chemical perception belongs at a different boundary from identity
Area 2. Research-only, no native files changed. Pin: `4aa429014f4a06ddc96b5140081389e98d477b6b`, main checked `d8bce5d6c5147b59b21cd331584a1efc85435c44`; no intervening native `ziwago/` changes found. CPU, torch from existing public environment, actual GPT-2 BPE assets (hashes in scripts/receipts). This wave is independent of the earlier DHT fixed-reference experiment.

## Localized gap
- `ziwago/organism/flat.py:2245`: `compute_stimulus_vec64` calls its fixed length/stop word weights "ACh", yet reads **no live ACh**. Positive uniform scaling cancels under unit normalization. `compute_clause_attractor_poles` (5424 onward) filters inputs and uses static native cue/SDR, CA3 salience and habituation; `cognition/language/parts/readout_math.py:43` has no live chemistry argument.
- `Flat._prepare_language_query` (2470 onward) resolves native poles *before* actual physical preparation. The existing opt-in consistent path `cognition/language/query_preparation.py:195` forms a fixed normalized sum of native pole and transmitted ordered source. Neither stage reads the current ACh/NE/DA state in this one-pole route.
- The organism still genuinely uses chemistry: `Integrated.tick` (1343–1354) advances real physiology and validates/consumes the admitted bundle; `modulator_bundle` (1681 onward) applies chemistry ablation while preserving energy/phase. Do not equate the static lexical weighting with this real physical actuation. Native preparation is distinct from downstream physiological recurrence, and from actual memory ownership.
- Native source imprints were performed using `ReadoutBanks._imprint_ca3_pole` on actual filtered q and full source IDs; this fixture bank aliases 8 source cues into only 3 native rows in both seeds (indices [0,0,0,0,1,1,2,2]). No artificial row separation was inserted. The nearest stored pole must not be interpreted as proof of unique source identity.

## Controlled initial-chemistry experiment
Preregistered in [PLAN](PLAN.md). Fresh Flat 4×256 native organism seeds83/84, eight actual BPE source cues arranged into four contrast families: two Chinese characters, signed number, negation, reversed actor. 432 independently initialized cases = **864 actual native physical query/motor ticks**, actual preparation via `Flat._prepare_language_query(... fast=True)`. No SLL training, no episodic stores, no changes to any tested readout anchor tensors during query. One native local imprint bank is initialized per case, not an acquired end-to-end task.
- Direct validated assignments to the live chemistry-owner initial scalars ACh/NE/DA. Iso-ACh+NE=1, three levels .125/.5/.875, DA-only controls and the real chemistry-off flag; the physiology advances natively thereafter (not a continuous clamp, not matching exact downstream ACh+NE). Recorded initial admitted core bundle, post-tick actual chemistry, native selection/telemetry, both physical action_context tensors, router, EC, gated EC, DG, CA3, context, mesh and spikes. The pre-tick readout and physical query use the same source. The raw controlled experiment does **not** capture the immediately post-advance consumed bundle; later warm experiment does.
- Arms native, consistent, fixed angular, scaled uniform, bounded angular gating. Ordered source transmitted once by existing native function. Hypothesis inspired by afferent/recurrent weighting, not a biological parameter estimate. `gate.py` uses angular fraction 0.25+0.5×ACh, 60° cap, returns native anchor when tangent is degenerate; chemistry-off fixes fraction to .5; no direct answer or source membership lookup. In the fixed arm same angle with constant .5; in scalar arm multiply the unit query by positive scalar then normalize.

### Main result
For iso-vigilance low vs high initial conditions (16 paired source/seed cases; 32 physical prep/motor comparisons):
| Arm | raw & selected exact | resolved query exact | mean L2 query drift | DG / CA3 exact physical |
|---|---:|---:|---:|---:|
| native | 16/16 | 16/16 | 0 | 32/32 / 32/32 |
| consistent | 16/16 | 16/16 | 0 | 32/32 / 32/32 |
| fixed angle | 16/16 | 16/16 | 0 | 32/32 / 32/32 |
| scaled | 16/16 | 0/16 bitwise | 6.07e-8 | 32/32 / 32/32 |
| gated | 16/16 | 0/16 | .52506 | 0/32 / 0/32 |

Native/consistent/fixed have changed router, EC, gated EC, context at both levels, despite unchanged query and binary DG/CA3; fresh mesh/spikes unchanged. Wide gated movement changes actual input/router/EC/DG/CA3/context in all 32/32 comparisons, not mesh/spikes. DA-only and chemistry-off contrast exact across all 32 physical hashes and all pre-query outputs (native/consistent/gated); no unbounded effect asserted. All conditions keep the same selected row and nearest stored row, minimum anchor cos .5 at high gain. The scaled control demonstrates why bitwise hash difference alone is not meaningful.
- Eight contrast pairs (4 families ×2 seeds) selected same row in every arm; native physical query collapsed all 8. Consistent distinguishes 8/8 at each chemical level (mean L2 .5072), wide gating distinguishes 8/8 but low ACh shrinks contrast to .3353 and high expands it to .6345. Same-source chemistry displacement .525 is larger than many contrast distances; a fixed source receipt remained exact, but is not semantic knowledge.
- Diagnostic unique-nearest neutral reference (fresh mid-state physical observations, 8 source cues per seed, 32 low/high queries per arm; ties count as failures; no classifier in runtime, no actual DHT retrieval claim):

| Arm | query | EC | DG | CA3 | context |
|---|---:|---:|---:|---:|---:|
| native | 0/32, all tied | 0 | 0 | 0 | 0 |
| consistent | 32 | 32 | 32 | 32 | 32 |
| fixed | 32 | 32 | 32 | 32 | 32 |
| scaled | 32 | 32 | 32 | 32 | 32 |
| wide gated | 32 | 9 | 3 (11 ties) | 4 | 9 |

**Critical negative:** stable CA3 winner, stable exact source, and correct 64D cosine ranking do not guarantee stable downstream physical identity. Wide live ACh rotation destroys fresh EC/DG/CA3 discrimination despite positive query-level invariance. Do not promote this arm to default; diagnose/trust-region at the physiological readout, not merely angular distance or selected address.

## Natural history and realistic concentration scale
[Protocol](natural_plan.md), seeds85/86, four final sources, repeated or alternating actual native sensory history of 64 ticks. No manual chemistry assignment, no clamp, no progress through artificial time. 48 independent runs = **3,168 physical ticks** (3,072 actual warm history, 96 query/motor). Three arms consistent, gated, fixed; exactly matching prior actual chemistry/bank/context/consumed bundle receipts in all 16 matched sets. Each raw consumed ACh/NE/DA receipt matches the native owner at the checked `life.modulator_bundle(core, raw)` seam.
- Natural ACh after repeat .536414–.537271; alternate .536902–.537296. Within seed/history pair delta .0000259–.000488, not the broad .75 test intervention. Stock and fixed query bitwise identical across histories 8/8, natural gated perturbation 8/8 mean L2 .0001866 (max .0003854). Histories already change downstream states without any query gate, so no causal attribution to ACh alone across different histories.
- Matched same-history gated vs fixed/direct consistent: query mean L2 .02569; actual physical DG/CA3 differed 31/32 each, EC/context differed32/32; mesh22/32, spikes2/32. Fixed vs consistent are mathematically equivalent on tested angles (mean L2 7.45e-8 floating differences, DG/CA3 identical32/32). Strong physical sensitivity even for naturally observed absolute ACh deviation around .537; no behavior/quality improvement shown.
- No proof ACh alone encodes meaning; small natural input dependence observed and broad artificial sweep should not be assumed physiological range.

## Primary sources and interpretation
- Hasselmo, Schnell, Barkai (1995), rat CA3 slice measurements plus recurrent network model, [J Neurosci](https://pmc.ncbi.nlm.nih.gov/articles/PMC6577857/): differential suppression of recurrent excitatory transmission motivates a distinct afferent-vs-retrieved weighting, not relabeling lexical length as transmitter activity.
- Prince et al. (2021), [PLOS Computational Biology](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009435), experimental/model work separates cholinergic and noradrenergic effects on mossy fiber and recurrent CA3 circuitry; ACh-specific recurrent effects do not justify substituting ACh+NE as a universal control axis.
- Palacios-Filardo et al. (2021), [Nature Communications](https://www.nature.com/articles/s41467-021-25280-5), pathway-specific inhibitory modulation favors entorhinal vs CA3 influence in CA1. Circuit-selective effects support maintaining two channels, not freely rotating an address.
- Yu & Dayan (2005), [Neuron](https://pubmed.ncbi.nlm.nih.gov/15944135/), expected vs unexpected uncertainty model; useful hypothesis rather than measured correspondence of Ziwago chemistry.
- [A synaptic signal for novelty processing in the hippocampus (2022)](https://www.nature.com/articles/s41467-022-31775-6) direct in vivo recordings and computational model: dentate novelty can bias attractor states; supports evaluating transition stability, rather than assuming input-to-output monotonicity.
- [Cholinergic-sensitive theta oscillations in memory encoding in mice (2024)](https://pubmed.ncbi.nlm.nih.gov/38331584/) receptor-specific interventions distinguish encoding-associated oscillations; does not establish a universal 64D angular law.

## Validation and reproducibility
50 tests passed, 3 skipped (native query preparation, role parity, chemistry receipts and 12 candidate unit cases). See tests.log; skips are not counted as passed. Source pin, asset hashes, runtime SHA in receipts. Source checkout unchanged. Run with prepared dependencies and `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`. Example:
```bash
python probe.py --source /path/pinned-source --assets /path/assets --out receipt.json
python summarize.py receipt.json summary.json
python natural.py --source /path/pinned-source --assets /path/assets --out natural_receipt.json
python natural_fixed.py --source /path/pinned-source --assets /path/assets --out natural_fixed_receipt.json
python natural_summary.py natural_receipt.json natural_fixed_receipt.json natural_summary.json
python gain_probe.py --source /path/pinned-source --assets /path/assets --out gain_receipt.json --calibration gain_calibration.json
```
For archived files, concatenate ordered `*.part-00` etc then decompress (`cat receipt.json.xz.part-* | xz -dc > receipt.json`); unsplit `xz -dc natural_receipt.json.xz`. SHA256 manifest for original compressed streams supplied separately.

## Gain selection and held-out rejection of direct cue rotation
[Preregistered selection](gain_plan.md). New calibration sources (weather Chinese, numeric glyphs, negation, reversals), seeds87/88. Fixed reference and six positive angular slopes; same initial live chemistry conditions, actual native two-tick query preparation. **336 calibration runs / 672 physical ticks**, all bank/selected pole identity unchanged across slope. Choose largest slope with no loss of any fixed-correct unique neutral-reference recognition, on *all* physical channels before looking at heldout. Result:

| ACh slope | q | EC | DG | CA3 | context | mean same-source L2 drift |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 32 | 32 | 32 | 32 | 0 |
| .025 | 32 | 32 | 31 | 31 | 32 | .02850 |
| .05 | 32 | 32 | 30 | 29 | 32 | .05699 |
| .10 | 32 | 32 | 20 | 17 | 32 | .11394 |
| .20 | 32 | 30 | 6 | 7 | 30 | .22750 |
| .35 | 32 | 11 | 5 | 10 | 11 | .39111 |
| .50 | 32 | 9 | 1 | 4 | 9 | .52161 |

Even the smallest tested positive slope fails the preregistered zero-regression criterion. The frozen selection is **0** (selection artifact gain_calibration.json saved before starting heldout). Not a proof that every infinitesimal slope is unsafe, nor a request to optimize to the calibration examples.

Heldout seeds89/90, disjoint cue families (diacritic, sign, negation, role reversal), **96 independent cases / 192 physical ticks**. Compare selected fixed policy and original wide slope; the selected zero policy is the fixed baseline, counted once. Both preserve native selected pole/bank identity. The fixed policy remains 32/32 on q, EC, DG, CA3, context; wide .5 is 32/32 on q but 10/32 EC, 2/32 DG, 5/32 CA3, 10/32 context. This is a genuine held-out replicated physical failure, not a learned retrieval benchmark. Total gain sweep + heldout 864 physical ticks.

### Conclusion and next work
**4,896 archived successful physical ticks in wave 06**, comprising 1,824 query/motor ticks and 3,072 warm history ticks; 912 fresh or warmed query cases. All neutral-reference diagnostics, no SLL learning, no GPU, no end-to-end acquired A/B. 50 passed / 3 skipped. No production patch. Reject the direct chemical rotation mechanism as currently formulated. The existing stable ordered input plus actual downstream chemical actuation is more robust. Preserve stable source/reference and owner evidence; test future chemical control as a pathway-selective gain or uncertainty signal that does not alter identity. The actual *physical* basin/recognizability must govern admission, not merely 64D cosine or readout winner. For later Area 2, separate chemical gains on role/relation weighting from input identity, and calibrate under real learned recurrence before claiming cognitive benefits. Reusable research code for Prince et al. is [their linked model repository](https://github.com/lyprince/mossy-fibre-ca3-ach-na/tree/draft).

Next highest priority **Area 3**, occurrence-anchored role evidence on actual native trainer/query bridge (wave05 showed onset versus terminal writer mismatch). Inspect current Frontier03.2/03.3 separately; avoid duplicating geometry or synthetic independent witnesses. Test whether actual observed source spans and ordered context can certify a reversible role transport without response IDs, with explicit ambiguity/repeated-filler/unknown cases and no semantic claim absent genuine learned evidence. Area4 later: actual writer receipt → verified directed trajectory with missing/unlicensed owner as a boundary. This negative result motivates preserving role identity independently from mutable perception before attempting more flexible dynamics.
