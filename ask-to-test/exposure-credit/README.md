# Issue #22 — delayed immediate Genesis credit on a physical historical event

Independent request [8133265749](https://github.com/GitMaxer/lane1beta/issues/22#issuecomment-8133265749), direction1, exact source [a1666d0](https://github.com/GitMaxer/lane1beta/commit/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844). CPU PyTorch2.14.1+cpu, seeds173/191. Native GenesisSynapse component with actual PDSR projection and gates; separate actual small 2×32 MoE cortical physical owner with target-blind source inputs, fixed routing to the exposed column, real native old trace-ring event and native inject_apical_error call. No forced spike, no production source change. Target signal +/−/0 delivered only after physical source exposure, explicit da_phasic=0 isolates immediate supervised factor, no claim of delayed-DA physiology equivalence. All exact runtime-tree before-images restored; no elapsed tick or trace advance in the lesson itself. Three successful guard runs, one initial wrapper failure explicitly preserved.

## Mechanism and causal measurement

Native [GenesisSynapse.learn](https://github.com/GitMaxer/lane1beta/blob/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844/ziwago/core/synapse.py#L1753) uses current z_pre in x_trace = .6 * supplied pre-event + .4 * live z_pre. Default tau_x=20ms; after an old unit exposure, one additional repeated 1ms input makes z_pre=1+exp(-1/20)=1.951229, x_trace=1.380492 instead of 1.0; a novel or silent input makes old contact x_trace=.980492. Prior event and gate are kept identical, later physical event changes live trace. Diagnostic exposure-only substitution temporarily sets z_pre to the captured earlier value during the actual lesson and restores the present trace immediately afterwards; no proposed permanent state rewind. Compare stock to diagnostic at **same delayed anchor** and to same-tick control. Positive and negative lesson signs, zero signal, repeated/novel/blank input, actual old PDSR gate applied, repeat with both masked-dense-row and indexed-row PDSR paths. Initial weight .1 inside excitatory bounds, plus explicit zero-bound control.

### Component

At .1, repeated input +38.0568% positive contact delta and +38.0833% negative magnitude vs same tick (both independent seeds). Novel/blank old contact delta ratios .98008 positive/.98075 negative. Zero-weight positive ratio 1.3804918 matches the simple formula; negative lesson clipped to zero at bound, ratio undefined, not "0% effect." Zero error no weight change. Actual dense-mask and indexed-row PDSR gates, drive, trace, eligibility and fast/slow/combined deltas exact for all 24 matched cases per run (72 total, zero-control included). 144 component branches in three successful runs. The later novel pre column does enter live trace but is masked from the immediate homosynaptic term by old transmission gate; heterosynaptic and other effects are not declared absent. Raw deltas/logits, old gate, current and historical traces, eligibility and clock are recorded. The first reporting wrapper hit ZeroDivisionError on the negative zero-bound denominator after complete 48 component branches; corrected ratio null, independently reran zero and both interior seeds, preserve original failed wrapper receipt.

### Actual native physical trace ring

Both seeds emitted eight real original FF pre events from the scripted sensory exposure; no actual PYR postsynaptic spike at that old exposure, recurrent credit remained zero. The actual old receipt still hashes identically at lesson tick2; old FF pretrace first8=1→1.951229 for repeat. Native same-tick vs repeat delayed FF whole synapse L1 delta increases 46.4578% / 46.6669% seed173 (negative/positive) and 43.7300% / 43.9335% seed191, because physical history also changes other owner fields. **Matched delayed-anchor diagnostic** isolates the live pretrace: stock repeat / exposure-trace control ratios 1.37500,1.38042,1.38083,1.38074 across two seeds/signs, reproducing ~38% amplification. Novel and blank controls recorded with their real weight/eligibility effects; zero teaching no delta. All 48 independent native ring branches across two seeds restore full owner exactly, 24 additional zero-weight component run ring branches repeat seed173 (not independent). No elapsed physical tick consumed by lesson; actual pretrace unchanged after lesson, original receipt intact.

**Result:** measured immediate historical credit depends on a later repeat even though older event/gates are selected correctly. This is a true chronology dependence of the implemented mixed immediate/current eligibility policy, not a bug in the physical clock or old ring retrieval. Whether this is intended recency-biased temporal credit versus an error requires explicit policy specification. If desired claim is strictly exposure-time immediate credit, it fails; same-delay exposure-time substitution removes the demonstrated amplification. Keep live eligibility/DA policy separate from immediate historical pretrace, prove tests for native callers and preserve endogenous learning behavior before proposing a production change. No claims about G3 or language quality.

## Reproduce

From exact source checkout and ledger, one bounded Linux process:

```bash
export PYTHONPATH="/path/to/pinned/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in 173 191; do
  python ask-to-test/baseline/linux_guard.py python \
    ask-to-test/exposure-credit/native_delayed_credit.py --seed "$seed" --initial-weight .1
done
python ask-to-test/baseline/linux_guard.py python \
  ask-to-test/exposure-credit/native_delayed_credit.py --seed 173 --initial-weight 0
```

[Summary](summary.json), [seed173](cpu-173.jsonl.gz), [seed191](cpu-191.jsonl.gz), [zero-bound control](cpu-zero-173.jsonl.gz), [initial report error](initial-wrapper-failure.stderr). Guard peak245MiB, all corrected exit0. Raw records include exact state hashes, actual physical events, teaching matrix, old and live pretrace, eligibility before/after, full deltas and elapsed clock.
