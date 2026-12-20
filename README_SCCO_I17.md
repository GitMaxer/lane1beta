# Ziwago SCCO I-17 — Transactional Functional Credit

## Scope

Additive research sidecar around I-16 `EpisodeLedger`. No existing host or I-16 source files changed. The new class `TransactionalCredit` registers explicitly completed learning intervals, protects against duplicate committed operation IDs, checks zone identity, rolls back failed addressed transfers, and saves a validated JSON ledger bound to matching FF synapses. This is transaction integrity for observed net-weight attribution, not yet FEC-based selection, causal assignment of credit, or live NREM integration. No new decoder, chemistry, or physical clock.

## Transaction contract

- Exclusive, quiescent, consistently ordered collection of distinct native `GenesisSynapse` objects, single owning thread. The caller guarantees the complete learning interval and supplies real host clock and per-zone nondecreasing generation IDs. The sidecar does not execute the host or validate the truth of caller-provided outcome/loss.
- `begin(episode, tick, epochs)` reserves a strictly increasing episode ID, advances expiry, captures transient dense fast weights, and returns an opaque process-local token. No simultaneous pending observations. `commit(token, tick, loss, epochs)` requires a later tick and exact token. Compute I-16 ledger changes on a private copy and publish on success.
- `abort(token, tick, epochs)` reserves the used ID permanently within the current ledger history, clears all prior attribution conservatively and leaves physical host state alone. Host learning is not rolled back; the caller must restore a full host snapshot if required. The abort accepts the previously bound external epoch list even if native counters changed during the interval, after which generation synchronization is required.
- Every ordinary operation verifies the actual native `total_pruned` and `total_sprouted` counters as well as external generations. `notify_generations(tick, epochs)` requires an explicit epoch increase for zones whose native counters changed, refuses counter rewind, and invalidates claims only in changed zones. This detects counted prune/sprout ABA even when mask/weights return to the same numerical values. It cannot detect arbitrary direct writes or topology changes which bypass/reset counters and are not reported by the caller. Generation is zone-granular, not a per-contact unique ID. It conservatively discards valid claims in the same zone. Receipts may remain with no claims. No automatic host mutation hook. If topology changes during a pending interval, abort and notify before starting again. Replace/reorder/rebind only through an explicitly matching new sidecar; restoring host checkpoints requires reconstructing from the matching saved ledger.
- `capture(operation, episode, tick, epochs, cues, factor)` uses a strictly increasing successful capture operation ID, separate from episode IDs. A fresh operation ID may intentionally transfer another fraction of the same surviving share. Zero transfers still commit an operation ID. Expired episodes are rejected. Work on a private ledger copy and sparse undo log of the candidate episode's tracked contacts (both fast and slow scalar values). On an exception in I-16 capture, restore these scalars and discard candidate ledger; operation ID is not consumed, retry is allowed. Tests inject failure after physical writes. This is in-process exception rollback for the native I-16 addressed write set, not crash recovery, concurrency control, or protection against arbitrary unlogged mutations or device failure during rollback.

## Persistence

`save(path,tick,epochs)` refuses a pending transaction, stages expiry and validates claims, then writes a temporary JSON file in the same directory, flushes/fsyncs it and atomically replaces the target. Failure before replacement restores prior ledger and preserves old file. Not a multi-file atomic host checkpoint, no directory fsync or crash-consistency guarantee. `load(path,synapses,tick,epochs)` requires exact physical clock and SHA-256 binding of native FF fast/slow weights, masks, tags, dtype, shape, bounds, external epochs and topology counters. Validates unique JSON keys, increasing IDs, finite same-sign claims, per-contact mass, expiry and capacity. Max input file 16 MiB. No pickle. The binding is not authentication or a complete host fingerprint; no protection against intentional alteration of valid ledger data or replay of an older *matching* host/ledger pair. Operation high-water marks persist across normal save/load. Caller must coordinate this sidecar with host snapshots; do not treat it as a complete checkpoint.

## API

```python
from ziwago.scco.transactional_credit import TransactionalCredit
syn = [col.w_ff for col in core.moe_cortex.columns]
epochs = [0] * len(syn)
credit = TransactionalCredit(syn, epochs, capacity=24,
                             max_claims=4096, per_episode=256, ttl=4096)
token = credit.begin(0, int(core.chemistry.tick), epochs)
# caller completes actual training presentation, decoder learn, record_credit
credit.commit(token, int(core.chemistry.tick), loss, epochs)
# On failed learning, instead call credit.abort(token, tick, old_epochs).
# Save only at a quiescent boundary; restore matching host snapshot separately.
credit.save('episode_credit.json', int(core.chemistry.tick), epochs)
# Restored matching native synapse collection and externally restored generations:
# credit = TransactionalCredit.load('episode_credit.json', syn, tick, epochs)
# On isolated research copies only:
# credit.capture(0, 0, tick, epochs, cues_by_column, factor=.1)
```

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python run_transactional_17.py
```

The assay uses reduced actual Ziwago (3x64 CPU, new seeds 3001, 3109), 48 awake synthetic sensor-class learning intervals at 12 ticks each, real local plasticity and existing `SpikingLanguageLoop.learn`, actual queued `record_credit` cues. I-16 direct observer is evaluated on the *same* learning trajectory; checks all registered claims and expected values on every interval. Post-training FF-only capture/fault injection/save/reload/generation update are performed in independent copies, not on live host. Diagnostic recognition uses 36 held-out noisy cues per seed with full existing runtime restoration; no post-capture behavior comparison. Native topology counters remain constant during this short training assay (guard enforces). Native ABA fixture separately performs actual prune/sprout on a 1x1 synapse and manually restores numerical values to demonstrate that same-address/same-weight no longer suffices.

Persistent ledger sparse, transient begin/record still use dense snapshots, candidate ledger copied on operations, digest requires full FF traversal and CPU copy. Undo log only touches the candidate episode's addresses; this is not a measured total memory or execution speed improvement. No GPU validation, no existing host checkpoint integration, no active FEC/REC gate, no live NREM, no functional improvement claim. Next: native per-contact generation and local update receipts, explicitly budgeted real confirmed outcome / independent functional utility, coordinated host+ledger checkpoints, then guarded live consolidation and sequential behavior controls.

## Final measured results

134 tests pass (11 new). 96/96 observed commits exactly match direct I-16. 1152 training ticks plus 864 restored diagnostic ticks.

| Metric | Seed 3001 | Seed 3109 |
|---|---:|---:|
| Persistent claims | 4096 | 4096 |
| Active receipts | 16 | 16 |
| JSON checkpoint bytes | 133234 | 134972 |
| Actual contact transfers rolled back | 175 | 106 |
| Claims invalidated at zone epoch update | 1867 | 1649 |
| First successful transfer L1 | 0.0113477577 | 0.0056275045 |
| Max sum error | 0 | 9.313225746e-10 |
| Held-out pre-capture diagnostic | 24/36 | 23/36 |

Both normal and post-restore follow-up captures exactly match independent copies, both injected failures roll back exactly, both duplicate IDs and stale epochs rejected. Original host FF weights and tags unchanged. The diagnostic recognition result is not a measurement of protection or consolidation benefit.
