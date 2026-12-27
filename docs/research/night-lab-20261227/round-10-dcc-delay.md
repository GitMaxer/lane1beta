# Round 10 — DCC-only admission and the realised delayed-credit window

Baseline `801dbae4789897b401818626866c82b080418c0c`. CPU PyTorch 2.6.0+cpu, synthetic local readout and externally-clocked synapse; no native G3 replay, GPU, trainer change or released weight update.

## A. DCC consumes the same clock/partition even when ACL is disabled

`ReadoutRegulators.validate_acl_configuration` used to return before validating the clock when ACL was off. The legacy sequence/batch paths already called it before registering an episode, but the DCC-only path then silently coerced partition metadata with `max(1,int(...))` or failed after authorship of a new episode. The real local readout (32 dendrites, initial eight output columns, DCC on/ACL off) shows:

- `acl_dt=0`: sequence and batch reject, but CA3 pole count goes 0→1, vocabulary 8→10, DCC is allocated, and the complete raw owner digest changes. Direct token learn also allocates DCC before rejection.
- `acl_tile_size=1.5`, `0`, or `True`: sequence, batch and token calls silently teach with 32 one-row tiles. These are not canonical integer partition declarations.
- Existing DCC with 4 tiles then a wrapper partition of 16 rows: the legacy sequence and batch write before rejecting the two-tile observation. Direct token rejects without changing existing owner (positive baseline control).
- Nonfinite/negative direct DCC readiness inputs allocate a lazy controller on the old path even when tick refuses it.

Small patch validates shared clock and canonical tile metadata before either consumer writes and rejects incompatible existing **tile counts**; delays lazy DCC publication until its first accepted observation. Applies the existing nonnegative finite row-vector drive guard when DCC alone consumes it. When both disabled, unused config still does not gate the readout. ACL still runs its separate owner checks. Does not change equations, thresholds, update scope or the portable schema. DCC-only checkpoint does not store a row-partition width; same-count aliases are not authenticated by this patch. Invalid wrapper settings beyond the tested fields or downstream errors are not general transaction guarantees.

`tests/test_nightlab_10_dcc_admission.py` has 25 new tests: 23 actual baseline failures, 2 controls. All 25 candidate pass. Independent executable `tools/probes/nightlab_round10_dcc_admission.py` gives 72/72 exact ordinary rows (raw owner + portable + result digests), crossing both ACL and DCC flags, 8/16-row tiles, actual sequence/batch/token methods, 3 serial calls. All 12 malformed controlled receipts rejected before any raw change on candidate; all 12 changed baseline. Evidence `round-10-dcc-{baseline,candidate}.json`. This is a legacy readout path, not current Mesh language output; no speed claim. E/I/C/R=5/3/1/1 score 13, verified candidate.

## B. A nonzero stored eligibility does not guarantee a delayed third-factor write

Actual `GenesisSynapse.learn`/`advance_time`, two synthetic 4×3 dense exc fixtures (seeds19,73) externally clocked, one pre/post/error pulse, `f_mod=.6`, no DA, `ach=.5`, real `eligibility=[.75,0,.375,0]` on the first post row. Restore exact same primed state for every arm. Simulated quiet elapsed 1/10/100/1000ms (`advance_time`, decay_weights=False, plasticity enabled); then supply a silent zero-error event and cross threshold0/.15, f_mod0/.6, phasic DA−.5/0/+.5. 48 arms per seed, 96 total, plus two initial local learning calls. Local elapsed-time calls, **zero full-organism physical ticks**. Each arm checks eligibility against independent FP64 `E0 exp(-delay/1000)`, maximum absolute error 2.352e−8; no new hom coincidence so eligibility after the final learn is identical. Exact initial rollback after every study. Compare delta in both actual fast and slow reservoirs, not just requested `dw`.

Seed19 (f_mod=.6, threshold0):

| Delay ms | E00 | +DA actual Δw00 | −DA actual Δw00 |
|---:|---:|---:|---:|
|1|.74925035|4.772299e−5|−3.436682e−5|
|10|.74253738|4.728294e−5|−3.428575e−5|
|100|.67862809|4.319295e−5|−3.321753e−5|
|1000|.27590960|1.756060e−5|−1.674240e−5|

Positive signed DA yields positive physical change and negative yields negative at that contact, with expected asymmetry from actual protection/heterosynaptic law. **All 48 threshold=.15 arms (both seeds) have zero physical weight change**, even at a 1ms delay with eligibility=.74925. All zero f_mod and zero DA silence controls give zero as well. Threshold0 with nonzero gate and ±DA changes weight in all 16 arms, even without a current error. This is the explicitly documented current-coincidence threshold, not a bug in its implementation: it masks `dw` by `abs(hom_coinc)>=threshold`, so delayed-only DA cannot act through that optional window. A code contract in `flat.py` recognizes .15 in knowledge-pack policy; **not evidence that original G3 uses it or that a full organism invokes learn at silent ticks**. No threshold change, bypass, new trainer or biological claim. Raw `round-10-delayed-da-evidence.json` and two tests of `study` pass on both baseline and candidate.

### Research interpretation (diagnostic, not a new update rule)

- [Bellec et al., Nature Communications 2020, e-prop](https://www.nature.com/articles/s41467-020-17236-y): time-forward eligibility and a learning signal are distinct factors in an explicit gradient decomposition; the eligibility term is not itself proof that an approximate learning signal matches exact BPTT. A native experiment should log when the local trace was produced, actual external signal and materialized weight motion independently.
- [He et al., Neuron 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4660261/): distinct transient cortical LTP/LTD eligibility and monoaminergic timing were measured, supporting a delay sweep rather than an assumption that potentiation and depression use one effective window.
- [Brzosko et al., eLife 2015](https://elifesciences.org/articles/09685): hippocampal timing-dependent depression can be converted retroactively by dopamine under experimental conditions. It motivates measuring where an existing native eligibility survives but cannot directly prescribe this organism's parameters.

For exact-state G3 future evaluation, a useful non-training diagnostic is a receipt ledger with timestamp of eligibility production, delayed signal arrival, current coincidence magnitude, mask/energy gate, effective protected update and later content retention. Test real dispatch and route coverage (including silent windows), not just an artificially invoked local method. Separate observed `E!=0`, admitted current coincidence, actual nonzero `ΔW`, and task performance. No change until exact recipient identities, retention and ordinary parity gates are satisfied. E/I/C/R=5/4/2/2 score12. Verified native local **observation**, not a production policy proposal.

### Additional reproducible limit: same-count DCC partition alias (deferred)

Actual DCC-only 32-row readout, one active row index 8. After one real local update at tile width8, owner count=4 and readiness `[1.9999969e-7,.0352501869,1.9999969e-7,1.9999969e-7]`. Restore the exact raw owner independently for two further real updates: width8 gives same readiness; width9 also gives count4 but maps the row to a different owner zone, readiness `[.0307970475,1.9999969e-7,1.9999969e-7,1.9999969e-7]`. Both have identical eta `.3444266319` on each tile; no demonstrated weight-quality effect. This is a true identity ambiguity, not just malformed integer input. DCC-alone serialized owner stores number of zones, not width. A future versioned row-partition receipt should pin width and actual row range; old checkpoints with ambiguous width must not infer ownership. No new schema in Round10. E/I/C/R=5/3/3/3 score7, deferred.
