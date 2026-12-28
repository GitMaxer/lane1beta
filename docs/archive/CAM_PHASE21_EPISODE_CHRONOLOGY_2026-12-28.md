# CAM Phase XXI — explicit native query-address chronology for episodic stores

**Experimental bounded disposable source trajectory manifest.** No G3,
retrospective chronology reconstruction, actual Flat sleep activation,
or main mutation. Phase XX found 32/32 un-attested resident episodes on
each tiny native trained receiver (96 total), preventing strict SWR
consolidation of chronological edges. Independent training pairs are not
a trajectory just because stored in order. This phase implements the
missing admission seam; it cannot and must not automatically retrofit old
episodes or infer semantic trajectories.

## A. Explicit source trajectory and actual native ownership

A caller declares an immutable ordered list of (trajectory ID, step)
for each exact TRAIN pair in a disposable wave. All final non-continuation
TRAIN rows required; each declared lineage starts at step 0 and
advances by one for each of its actual presentations. Invalid steps
reject before any scoped write. The source digest binds the declared
source pairs, explicit trajectory declarations and exact pre-wave anchor,
not arbitrary reconstructed old state. This is a declared **synthetic
presentation trajectory** in the study, not verified real-world causal
or semantic chronology.

The existing exact training transport scope owns the immutable real
training manifest and query preparation receipts. Immediately after
actual native query preparation and decoder-query completion,
capture the query-address EC/DG/CA3 state already used by the native
episode writer. Require source/anchor/manifest identities, current
native clock, matching actual prepared query digest and identical live
query hippocampal owner state. Stamp the actual query tick, not an
invented sequence tick, and the previous actually observed tick in the
same explicitly declared lineage. Capture each query only once.

At the actual physical response terminal store, check same query and
same observed query-address EC/DG/CA3 tensor digest, actual contiguous
native terminal frames and terminal tick strictly after the query tick.
Pass chronology to the existing native store_episode boundary.
Require successful store to contain that exact attested record in
the resident bank. A duplicate/failed store does not become an
episode; a later observation referencing a missing stored predecessor
cannot prove adjacency. No payload-injected chronology is accepted,
no reconstruction from arbitrary storage order and no default behavior
change. The native training source, token credit, query computation,
episode data, replay priority, and actual physical clock otherwise
remain unchanged. The scope fails closed against unrelated, missing,
nonchronological or unowned records.

## B. Actual native observation experiment

Three small disposable Flat seeds. Explicitly supply two experimental
four-step synthetic presentation streams interleaved in the actual
training schedule. Baseline trains the same eight pairs without any
trajectory declaration; scoped arm uses real query-preparation and
terminal-credit receipts. The actual native query address is the
one selected for episodic storage, not a reconstruction from response
tokens. Scope does not assume world-semantic or higher-level language
causation from the declaration.

For seeds 17/31/53:
- baseline 54 actual physical training ticks, 8 resident episodes
  each, 0 attested rows;
- scoped 54 physical training ticks, 14 actual spiking updates, 8
  stored episodes each, **8/8 native chronology attestations**.
- Query ticks 2,10,16,24,30,36,42,48; terminal ticks
  8,14,22,28,34,40,46,54. The link previous_tick is the actual
  previous query observation within that explicit lineage, not
  previous storage index.
- 6 proved resident adjacent pairs each (18 total); baseline 0.
  Two independent interleaved four-step trajectories, no cross-lineage
  or guessed missing edge.
- On a separate **cloned** native episodic owner from that actual
  resulting trained Flat, four real isolated sleep/SWR cycles per seed
  with native chronological provenance-only scheduling, 12 actual
  accepted edges each (36 total). No actual Flat SWR, language replay,
  physiology or ATP claim. The original exact Flat snapshot is
  unchanged by clone work and the initial anchor is restored.

The independent receipt audit cross-checks each actual query clock/hash
and terminal observation, explicit step and previous query tick,
actual resident chronology, and the clone replay windows against the
same native provenance-adjacency predicate. 24/24 records and all
36 clone transitions pass. Source
`41cf691f1ea042b044ee539a7d4c75e85d301392ef9b8b9b1f1071bad8297bd7`.
[Raw receipt](cam_phase21_episode_chronology_2026-12-28.json),
SHA256 `b835b60ff37a5f8b20d036c5bdacdbadcccd1e30c26381ddf2b0c2a0fbe7526c`.
[Independent audit](cam_phase21_episode_chronology_audit_2026-12-28.json).

**Decision:** the missing native chronology admission path is now
implemented for an explicitly declared observed source trajectory
and demonstrated on real bounded native stores. Do not retroactively
label the 96 unauthenticated Phase XX episodes, and do not activate
live Flat sleep automatically. Actual production corpus trajectories
must carry appropriate independent declarations and physical
provenance; live integrated sleep/resource budget, old skill retention,
free language and G3 preflight remain required.

```sh
python -m tools.probes.cam_native_phase21 --seeds 17 31 53 --out phase21.json
python -m tools.probes.cam_episode_chronology_audit phase21.json --out audit.json
python -m pytest -q tests/test_cam_episode_chronology.py
```

## C. Validation

Exact Phase XX comparison, default inference 27/33 raw, 33/33 under
the explicit latency/process-pointer projection, exact raw restored
owner and wake ticks. Three default training seeds match initial,
whole cortex, SLL, RNG, clock, training metrics and native free
receipt; full raw posttraining hashes differ across processes,
while within-owner exact restore succeeds in each checkout.
[Parity receipts](cam_phase21_default_parity_2026-12-28.json).

Selected CPU contract + CAM: **3,243 passed, 8 skipped, 15 subtests
passed**, 256 selected entries (249.57 s). Three new focused tests
including inert default hooks, scope admission refusal and native
query/terminal-store replay-clone fixture. NightLab/native-generation
seam **1,007 passed** (78.20 s, overlapping suites).
Compilation/diff checks pass.
