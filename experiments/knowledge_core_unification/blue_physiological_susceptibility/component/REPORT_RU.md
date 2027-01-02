# BLUE — Operating-point susceptibility and local dendritic credit

Physical source aa05ed1, Blue parent 77617753dcd4e12039daa8ad539efbce7f9a432d. Actual core classes, original earlier true basal afferents, no new Flat execution/CA3 source/decoder. Native default `DendriticTree.center_basal_drive=False`; earlier component studies enabled existing optional centering. Here explicitly compare both operating points and keep native default untouched. Tonic 1.5 reference and 4.0 predeclared component challenge shared in each experiment; not equivalent to actual Flat physiology. No forced native threshold/spike or external lexicon target.

## 1. Fixed-plateau analytic apical susceptibility

`apical_credit.py` derives local dg_tree/d(w_apical_gate) for the actual unmodified branch equations at exposure time, holding hard plateau predicate fixed. Uses actual branch_v, bap_time, Mg gate, branch activity, apical voltage and alpha from step; analytic chain includes existing centered tonic subtraction, clamp, saturating g_tree tanh. Refuses learning near an ignition discontinuity (distance≤0.1mV). Four exact finite-difference and no-op unit controls at actual DendriticTree confirm the continuous derivative away from hard transitions; zero apical voltage relative to rest gives zero gate derivative.

On previously archived basal input, new component seeds 15701/07/11/13, own actual component output spike is local teacher (not a task label). Compare stock unchanged, small bounded first-order local apical update using measured derivative, same-norm cell-permuted sham, plateau-only rule with same endogenous error (not claiming native upstream apical teacher). Fits from independent FIT archive groups, held reference actual spikes frozen so changed self-spiking is not treated as learning. One measured update; η=1 exploratory, cap L2 .05, never normalize a tiny gradient to nonzero arbitrary dose.

| Context / tone | raw g_tree held mean | basal V_D held mean | Held actual spikes | Mean abs dg/dgate FIT | FIT plateau on |
|---|---:|---:|---:|---:|---:|
| uncentered 1.5 |7.1409|−9.864mV|6144|2.17e−5|0/344064|
| uncentered 4.0 |7.1690|−9.776mV|9216|2.24e−5|0/344064|
| centered 1.5 |0.03527|−64.912mV|0|3.22e−8|0/344064|
| centered 4.0 |0.03527|−64.576mV|226|6.09e−8|0/344064|

Raw operating-point mean differs strongly. Centered derivative smaller because subtraction cancels tonic and actual previously observed apical depolarization is weak; not automatically better apical trainability. Uncentered pair raw contrast ~0.02168 L2, margin ~0.01132; centered raw ~0.03588 and margin ~0.44644 on 1.5. More voltage separation but can lose all spikes. Apical platelet-only update exactly zero; derivative route nonzero but tiny max completed L2 ≤1.16e−5 uncentered, centered ≤1.3e−7. **No held Brier or spike change** vs sham or stock (to reported precision). The native hard-mask product with absent plateaus is exactly zero in these exposures, not a proven explanation of upstream training. 17 408 component-sample ticks. No semantic claim.

## 2. Component operating-point ablation: timing before saturation matters

`tonic_operating_point.py` reconstructs true native tonic term from actual uncentered tree branch_v/bap_time, Mg and threshold. Uses partial subtraction before the native tanh, exact zero=existing uncentered and full subtraction=existing centered endpoints verified with actual DendriticTree steps. No increase in total excitation. **Stock vs lowered tonic not dose-matched**. Within the lower-tonic arms partial/conditional-proportional/coordinate-permuted match actual total conditional on same own state (FP64 sums), no change to global FF. The permutation may alter per-cell drive, not add total. No learned threshold, no tuned source labels. Every λ evaluated on the same preregistered tone grid; 0 λ all arms exact no-op.

**After first four default ticks**: all 8 λ values and both tones yield unchanged spike rasters/MESH order contrasts (all 0/24 per λ and tone; partial lowers mean post g_tree from ~7.225 to .035 without effect on emitted identities in this specific component window). Existing state from first wave matters. Do not assert this mechanism is equivalent to native role-window, where other local feedback and chemistry differ.

**From the first tick**: same initial component state but not same established prefix. On λ=.875 reference tone 1.5, order contrast reaches 10/24 MESH pairs vs proportional6/24, permuted7/24, stock0/24, actual lower-arm first spike changes 48/48 vs both controls at measured per-tick total match≤1e−5. Not advantage in all λ/tones: at 4.0, λ=.9375 partial8/24 vs permuted12/24; at λ=.96875 partial9 vs proportional12. No HELD parameter selection beyond explicit exploratory hypothesis.

**Confirmation** fixed λ=.875 on new component seeds 15731/33/37/39 and five archive source groups previously not used for active intervention in this sweep (FIT/CAL stock only): 80 pair conditions at each tone. Reference 1.5: partial **23/80**, proportional18/80, permuted21/80, stock0/80; 160/160 actual first spike changes vs each lower-arm control with per-tick dose tolerance1e−5. 4.0: all arms 0/80 order contrast, although first spike changes in lower arms still occur. This is a limited component operating-point finding, not robust superiority, not equal dose relative stock, not reason to change default or activate conditional centering mid-window. In contrast with previous dose-preserving same-prefix interventions it demonstrates that an established physiological working point may dominate the eventual response. New controlled tests should determine safe phase-specific initial state / endogenous regulation with an actual responding owner, not simply subtract tonic in production.

Final verified receipts: 45 056 component-sample ticks each for from-start and post-prefix sweep +25 600 confirmation =115 712. Prior implementation checks and repeated numerical corrections were not added into these completed final receipt totals.

## 3. Local alpha plasticity under measured tonic null constraint

`alpha_contrast.py` proposes local 7D α coefficient update given actual internal component output error and exposure-specific analytic branch response. Projection onto per-neuron nullspace of observed FIT mean tonic vector; fixed same global norm vs plain local gradient and matched permuted-null sham, respect native alpha range 0.1…2.5. No readout training, no external target/factual key. Four further fresh component seeds 15717/19/23/29, two fixed tones, stock uncentered. Distinct from apical rule: control tonic contribution itself, not alter total current globally in native owner.

FIT projection L2 for plain ≈4.26e−3 (tone1.5), 3.35e−3 (tone4); projection reduced to ~4e−7 after FP32 weight materialization. At same mean update norm .00232/.00181, held baseline tonic rms plain5.33e−4/4.19e−4 vs contrast-null1.31e−6/1.02e−6 (≈400× reduced tonic drift in defined proxy), permuted-null matches. **No held spike or MESH order contrast in any arm**, Brier frozen no gain vs sham. This establishes a useful conditional algebraic protection property but not better knowledge. Do not declare nullspace a sufficient training policy. 8 704 component sample ticks.

## Totals and reproducibility

17 408+115 712+8 704 = **141 824 final component sample ticks** (multiple actual components per tick, never count as a Flat tick or independent source). Separately 11 regressions, including small synthetic finite-difference/actual component no-op; extra failed/diagnostic duplicate attempts excluded from final receipt accounting. Torch CPU only. No raw receiver weights or checkpoint accessed. `RAW_SHA256SUMS` for exact decoded JSON inside XZ, no lossy conversion.

```
P=experiments/knowledge_core_unification
Q=$P/blue_physiological_susceptibility/component
export PYTHONPATH="$PWD:$PWD/$P/blue_adaptive_synaptic_readout/component:$PWD/$Q"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s "$Q" -p 'test_*.py' -v
for script in apical_credit alpha_contrast tonic_operating_point; do python "$Q/$script.py" "$P/blue_single_physical_window/receipts" --output "/tmp/$script.json"; done
python "$Q/tonic_operating_point.py" "$P/blue_single_physical_window/receipts" --start 0 --output /tmp/tonic_from_start.json
python "$Q/tonic_operating_point.py" "$P/blue_single_physical_window/receipts" --start 0 --seeds 15731 15733 15737 15739 --fractions 0 .875 --sources 13231 13237 13241 13243 13247 --output /tmp/tonic_confirm.json
```
