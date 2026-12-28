# Independent fresh native Deep V37 idle compaction replication
Pinned branch source `35602e8552232797deb49e5e745296b701dfec16`. Existing source test suite 2 passed (1.58s). Fresh predetermined seeds1009/1013/1019 (rather than branch977/983/991); exact branch source probe, actual local GenesisSynapse 8×8 matched runtime snapshots and subsequent native USNeuronPool sensory+signed teaching, existing advance_idle vs explicit unit interval. Ordinary, native floor-boundary and HetSyn, interval1/2/8/32/128 with/without plasticity. No whole-organism idle tick skip or source modification. 

Fresh 90 matched pairs, 3078 actual sequential local idle ticks vs90 native idle API calls, **450/450 measured scalar bounds pass**, 24/90 exact idle and post-teach owner, 90/90 matching subsequent actual spike tensors. Max drive difference2.026558e−6, max weight difference1.534820e−6, max eligibility difference2.622604e−6. Source branch reported same24/90 full exact, 90/90 next spikes equal on different seeds. This independently reproduces finite FP32 roundoff and scoped treatment, **66/90 full state not exact**; matching next spikes here doesn't imply future or threshold-near spike parity. No elapsed wall-speed or power comparison. Need targeted native comparator boundary witness and separately natural margin distribution.

[Raw fresh native receipts](fresh-native.jsonl.gz), [source summary](fresh-source-summary.json), [pytest](pytest.txt), [guarded actual probe output](fresh-native.txt). Reproduce on pinned source:
```bash
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -s tests/test_research_idle_roundoff.py
python tools/probes/deep_research_v_idle_roundoff.py --seeds 1009 1013 1019 --output-dir "$OUTPUT"
```

## Actual threshold boundary counterexample (04:06)
New fixed seeds1021/1031/1033 (not prior source or replication seeds), 3 synapse modes ordinary/resource-floor/HetSyn, 32/128 idle intervals, two fixed native binary pre-spike patterns, plasticity enabled, same original native warmup and unit-vs-idle clone comparison. 18 native matched local idle pairs (1440 sequential local interval ticks vs18 native idle API calls). Retain matched full neuron snapshot and exact synapse arm-specific idle state restore before every actual subsequent step. No synthetic spike or forced output. First unshifted natural-threshold controls, then for **every** nonrefractory unit-side calibrated cell use native common `vth_shift` based solely upon its unit-side natural actual `theta_eff−v_s_pre_reset`, with offsets −1/0/+1 FP32 voltage ULP. Both arms receive identical shift, actual conductance and real native neuron step, record pre-reset voltage, effective threshold, refractory, spikes and error; then actual signed native learning. This engineered physical comparator margin is a deliberate counterexample search, **not natural occurrence rate** and not hardware measurements. No forced refractory release; 60 refractory-blocked cell calibrations excluded, no candidate-result selection.

| Condition | Actual matched next-step/teach pairs | Any pre-reset voltage difference | Actual spike tensor difference | Max native post-teaching weight L2 discrepancy |
|---|---:|---:|---:|---:|
| Unchanged natural native threshold |36|12|0|3.9866e−6|
| Engineered ±1 and 0 ULP, no actual flip |675|189|0|3.9882e−6|
| Engineered comparator, actual flip |9|9|9|**0.00152875**|

36 natural pairs, minimum absolute unit threshold margin among 228 nonrefractory cells .00736237 mV, maximum observed paired voltage difference one FP32 ULP **7.62939e−6 mV**, so no natural flip in this panel. Engineered 684 pairs (228 per offset): offset−1 0/228 flips, offset0 9/228 flips, offset+1 0/228 flips. Every actual spike reconstructed from comparator and refractory independently. 9 receipts represent **3 unique seed/interval/pattern/cell loci across two seeds**, repeated across ordinary/floor/HetSyn modes, not 9 independent random replicates. All at 128 idle interval, common threshold exact unit voltage and idle voltage +one ULP, native unit spike0 vs idle spike1, maximum local error L2 .9990 and actual signed-teach weight L2 discrepancy .00091193–.00152875 (383× max natural, not a population ratio). Example seed1033, HetSyn, interval128, pattern1 cell2: unit pre-reset −66.8262786865, idle −66.8262710571, identical effective threshold −66.8262786865, native refractory0 both; actual hard comparator switches, local teaching now materially diverges. Unshifted natural case still had the one-ULP difference but not enough to cross natural threshold.

**Conclusion:** scoped scalar decay bound can coexist with actual discontinuous neuron output & subsequent learning at a legal comparator boundary. Existing V37 exactness refusal is warranted; never infer full physiological/replay/token equivalence from scalar tolerances. Engineering a condition near the threshold does not say how often the full organism reaches it; before a future local approximate idle optimization, require a native comparator margin certificate and fail closed for boundary candidates, then full network causal budgets and real independent GPU qualification. Source unchanged. No optimization recommendation yet.

[Probe](native_comparator_boundary.py), [raw actual receipt](comparator-boundary.jsonl.gz), [independent recomputation](analyze_comparator.py), [summary](comparator-summary.json), [guard](comparator-boundary.stderr). 720 matched actual next-neuron/teach pairs =1440 actual local next neuron steps and signed updates. Reproduce with source pinned in PYTHONPATH:
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$LEDGER/ask-to-test/baseline/linux_guard.py" python "$LEDGER/ask-to-test/idle-v37/native_comparator_boundary.py" --seeds 1021 1031 1033
```
