# Ziwago SCCO I-18 — Local Synaptic Credit

Research release, opt-in. Baseline: I-17. No automatic host/NREM or production decoder switch.

## Design

`ziwago/core/local_credit_hooks.py` supplies a context-local observer; default is None. The host stores no observer attribute. `GenesisSynapse` invokes it around existing fast-weight writes in `learn` and `advance_time`, and at actual coordinate batches in `structural_plasticity` and `sprout_from_coactivity`. Native math and RNG are unchanged. `LocalCredit` extends `TransactionalCredit`: the first touched fast value is sampled, as are previously tracked contacts at interval start. Only these values are stored, not complete dense interval snapshots. Final values are gathered at commit. Net-growth attribution, attenuation, bounded selection, TTL, and transactional capture remain I-16/I-17 semantics. No attribution is made to a contact replaced during that interval; all other observed contacts retain their claims. Subsequent intervals may attribute new growth to the new contact. Native topology counters must agree with the exact observed event count. This is local invalidation, not a persistent globally unique per-edge generation ID.

After the first native weight operation per zone, the nonzero support is covered. Subsequent decay cannot introduce a nonzero contact, so no support scan is needed. Later learn operations inspect the requested update support. Native dense arithmetic, mask scans and CPU coordinate processing are still used. No assertion of sparse native execution or reduced runtime/memory bytes is made.

## Interface

```python
from ziwago.scco.local_credit import LocalCredit
synapses = [col.w_ff for col in core.moe_cortex.columns]
epochs = [0] * len(synapses)
credit = LocalCredit(synapses, epochs, capacity=24, max_claims=4096,
                     per_episode=256, ttl=4096, max_observed=16384)
q = credit.begin(0, int(core.chemistry.tick), epochs)
try:
    # Perform real training within this interval; obtain actual loss.
    # No evaluation rollback, arbitrary writes or consolidation here.
    credit.commit(q, int(core.chemistry.tick), loss, epochs)
except BaseException:
    if credit.pending is not None:
        credit.abort(q, int(core.chemistry.tick), epochs)
    raise
```

This is a usage sketch, not a runnable standalone training script. Supply a real, committed physical clock, exclusive synchronous owner and confirmed loss. Overflow fails closed at commit; `abort` discards attribution but does not reverse physical learning. `capture`/`save`/`load` retain I-17 behavior, including sparse undo and physical binding. JSON schema remains I-17; `max_observed` is a runtime scratch limit, not persisted; load uses its default. External topology changes outside observation require I-17 zone generation notification. Versions detect normal PyTorch in-place writes or tensor replacement during observation, not `.data`, raw storage or adversarial concurrent mutations; inference tensors without version counters are not supported. No combined host checkpoint or automatic integration into live NREM yet.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_local_18.py
```

Reduced CPU organism 3x64, synthetic cue classes (not language generation), seeds 3203 and 3307, 48 training intervals and 36 held-out windows each. Paired baseline vs local (4 physical runs, 2304 training ticks and 1728 diagnostic ticks). Local runs also compute dense reference for equivalence; this is intentional verification overhead. 96/96 receipts, claims and expected values match reference (growth summary tolerance 1e-10); both paired exported states and all 72 held-out predictions exactly match. No observed native topology events in these training runs. Separate controlled native prune/sprout test preserves 15/15 untouched claims, invalidates the replaced contact; REM coactivity sprout also tested. Save/load/capture exact in 2/2; seed 3203 actually moves 196 contacts, 3307 has zero transfers. Capture performed on isolated copies, not in NREM. 50/72 held-out classifications correct for both modes; no benefit claimed.

## Measured counts (two local runs)

| Metric | Baseline / pilot | Final I-18 |
|---|---:|---:|
| Weight values sampled at interval boundaries (I-16 dense vs local) | 2,359,296 | 1,061,956 |
| Candidate-mask cells scanned (I-18 unoptimized pilot vs optimized) | 24,772,608 | 11,796,480 |
| Candidate coordinate visits (pilot vs optimized) | 7,595,219 | 4,993,806 |
| Skipped repeated decay scans | 0 | 3,168 |
| Maximum distinct scratch contacts in one interval | — | 5,560 |

54.99% fewer sampled values, not total memory traffic. Mask-scan count reduction 52.38% is relative to I-18 pilot, **not** to the I-17 dense reference. Pilot results are preserved separately; optimized code is used for the final results. Dense native arithmetic and temporary masks remain, and Python sparse records can use more bytes than dense tensors. Timings include dense reference verification and concurrent tests; no throughput claim. The final paired runs showed no speedup in this setup.

## Validation and next work

142 regression tests passed (8 new). Real learning with nonzero errors, no production changes in default mode; exact host state comparison supports noninterference in the tested configuration. Functional causal credit, automatic live REC/FEC/SleepReview integration, stable per-contact IDs beyond a scoped interval, sparse GPU execution and natural-language benefit remain unproven. Next: use verified receipts to connect real outcomes and functional validation, and test opt-in live NREM capture with rollback, metadata coupling and resource accounting.

See `results/summary_18.json`, `results/local_18.json`, `results/local_pilot_18.json`, `results/tests_integration_18.txt`.
