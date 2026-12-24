# Ziwago SCCO I-16 — Episodic Responsibility and Memory Protection

## Scope

Research sidecar, no changes to I-15 host or existing source files. `EpisodeLedger` observes actual net FF fast-weight changes during an explicitly bounded learning interval. It uses an allocation convention, not a causal decomposition or a proof of functional relevance. Capture is an opt-in experimental operation on an exclusive, quiescent collection of native GenesisSynapse objects. In the actual host assay, capture is performed only in independent deep copies of FF synapses. No live NREM/replay integration, no protection of ordinary online slow-weight plasticity, no effect on existing replay queue or decoder. Native generic tags are respected as a gate, but never cleared by the experimental capture; generic tags do not establish provenance.

## Accounting model

At each connected contact with observed fast value f, keep a sparse map of episode IDs to signed shares c_e, all sharing the sign of f, with sum(abs(c_e)) <= abs(f) (up to floating roundoff). The remaining mass is unowned. When magnitude grows without sign reversal, assign at most the observed net increase to the current receipt. When magnitude decreases, attenuate all shares in proportion to abs(f_after/f_before); this is an explicit accounting convention, not measured attribution of a microscopic update. Zero/sign reversal invalidates prior shares. If a previously tracked contact's before value differs from the last observed value, invalidate its prior shares, never silently reattribute them. Changes that cancel within an interval and changes that leave the same observed value cannot be detected. Pruned contacts are invalidated when observed. The slow reservoir is not tracked by the ledger; only captured fast mass is removed from the corresponding share.

Records contain integer episode ID, tick and nonnegative loss. IDs strictly increase, time is monotonic. Keep at most capacity receipts, max_claims total (episode,contact) entries, per_episode largest net increases with deterministic tie breaking. Evict whole oldest receipts when over budget; expiry after ttl ticks is evaluated on record/explicit advance. Eviction/expiry never modifies physical weights or tags. No persistence/checkpoint format in this release. Native I-15 queue still needs its own lifecycle policy. Memory is bounded for persistent claims, not for temporary measurement: the observer makes transient dense CPU snapshots and enumerates/sorts candidate growth; do not assume speedup or reduced total byte use. Use an exclusively owned stable synapse collection in consistent order; no host identity, device migration, or generation/ABA binding. No cross-thread support. No capture through the general host transaction machinery.

Capture uses fraction*share, slow bounds, rounded actual delta and fast bounds. It skips impossible transfers, zero-rounded transfers, sign mismatch, missing tag/cue/connection, and changes whose rounding would exceed the share or violate the conservation tolerance. Unexplained changes invalidate tracked attribution at affected contacts. Remaining shares of other episodes are unchanged. Due to finite precision, realized transfer can differ slightly from fraction*share, but never exceeds the entire share; both actual slow change and actual fast reduction are bounded by that share. The returned max sum error is measured in Python double using native values; no claim of bitwise conservation in all cases. Does not remove native generic tags; repeated capture can be explicitly requested for remaining share. No automatic functional policy for selecting which episode to capture.

## API (isolated research)

```python
from ziwago.scco.episodic_responsibility import EpisodeLedger, fast_snapshot
ledger = EpisodeLedger(capacity=24, max_claims=4096, per_episode=256, ttl=4096)
synapses = [col.w_ff for col in core.moe_cortex.columns]
before = fast_snapshot(synapses)
out = core.life.present(core, cue, plastic_override=True)
stat = core.spiking_language_loop.learn(out, target, ids)
# Only record a completed, actually observed awake episode.
ledger.record(episode_id, int(core.chemistry.tick), stat['loss'], before, synapses)
# In a separate exclusive research copy, deepcopy BOTH ledger and synapses.
# cues_by_column is a list of matching 1-D native presynaptic cues.
# experimental_ledger.capture(episode_id, experimental_synapses, cues_by_column, .1)
```

`record_credit`'s bool indicates optional hippocampal storage, not whether the cortical queue got a record. The experiment checks the actual queue increment. It does not modify native record_credit. The above snippet requires the caller to guarantee awake phase and valid completed training intervals; no automatic hook.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python run_responsibility_16.py
python run_protection_16.py
```

Reduced CPU 3x64 host, no external corpus/checkpoint. Test-only PyArrow import placeholder inherited from earlier tests if dependency absent. 48 genuine awake synthetic class training presentations each at 12 ticks, seeds 2801 and 2903, real local plasticity and existing SpikingLanguageLoop.learn, native record_credit cue, criticality disabled, sensory calibration I-06. 1152 committed training ticks and 864 restored diagnostic test ticks. 36 held-out noisy cues per seed; recognition 22/36 and 16/36, no post-capture behavioral test. The diagnostic uses actual FF changes, no manual tags or weights. After training, fixed choice of last episode ID 47; compare I-15 qualified capture on copies vs ledger capture, same fraction .1 and same native cues. Each result measures amount beyond the entire recorded share at that contact, not just beyond .1 times share. Unrecorded mass includes truncated, evicted, invalidated, and initial weights; it cannot be called foreign or harmful in general. No equal-transfer comparison: ledger is deliberately more restrictive and transfers far less. All native FF weights/tags unchanged by diagnostic; host diagnostic restoration uses existing full snapshot helper.

| Metric | Seed 2801 | Seed 2903 |
|---|---:|---:|
| Active receipts / claims | 16 / 3934 | 16 / 4096 |
| Tracked physical contacts | 502 | 457 |
| Evicted receipts | 32 | 32 |
| Invalidated claims (operations) | 924 | 212 |
| Total fast L1 | 4.945728779 | 8.330185413 |
| Tracked fast L1 | 1.341461271 | 1.796080261 |
| Latest episode share L1 | .043669707 | .149803362 |
| I-15 actual transfer L1 | .151215445 | .495412083 |
| I-15 amount beyond recorded episode share | .139152006 | .403341418 |
| I-16 actual transfer L1 | .001206314 | .009206859 |
| I-16 transferred contacts | 62 | 154 |
| I-16 beyond recorded episode share | 0 | 0 |
| I-16 max conservation error | 0 | 9.313225746e-10 |

Other recorded shares unchanged in both I-16 branches. Bounds chosen by engineering decision, not tuned for behavior: 24 receipts, 4096 entries, 256 per receipt, ttl4096. Capacity pressure forced 32 evictions in each run, so 16 rather than 24 remained. The measured coverage is partial; no inference that the remaining weight is useless. Original host unchanged.

## Controlled protection assay

10 native single-contact fixtures (5 equal signed increments x 2 signs), three branches each. Two equally sized observed contributions on same FF contact; target half of old share, half of new share, or no capture, then impose same opposite fast-weight change equal to one of the original contributions. Use ledger's proportional cancellation convention. Retained old signed mass (captured portion + surviving fast claim, normalized to initial old claim): no capture .5, old-targeted .6666667, new-targeted .3333333. It tests accounting and reservoir isolation, not trained task retention, not actual conflict-learning dynamics, and does not model subsequent changes to slow weights. No functional claim or evidence of improved language.

## Next

Bind receipts to committed host learning transactions and topology generations; explicitly handle decay, homeostatic scaling, checkpoint restore and replay. Add safe persistence and separate queue expiry policy. Evaluate functional selection (FEC) using independent past/future samples and actual post-interference behavior, then test live NREM capture against equal-transfer, equal-replay controls. No claims of global speedup, full GPU or pretrained checkpoint compatibility.
