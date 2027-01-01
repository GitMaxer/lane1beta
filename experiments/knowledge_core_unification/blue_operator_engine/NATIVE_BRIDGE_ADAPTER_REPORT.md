# Native PreparedSession: explicit read-side integration contract

## Scope

New modules only (`native_bridge_adapter.py`, fault tests, archive replay),
no core/default change, monkeypatch or new physical ticks. Existing
`FixedQueryProvider` was a qualified *test harness* with monkeypatches
and observed single-case lifecycle; this module exposes direct host
callbacks, not a harness. It does not own fact/inference/uncertainty,
lexical scores, learned W, physical state, clock or native execution.
The cache is the existing immutable `PreparedSession` page-only payload
(default96B, `cache_nodes=False`) with one active session per adapter.
Current g is applied afresh on every bridge call. No additional cache
of whole resonance, source h array, model generation scores, tokens or
physical outcomes; only query/frame identity, opaque lifecycle tokens
and positions/clock metadata retained. Explicit `enabled=False` default.
The numerical reader's caller still enforces the declared work cap;
this module is not a budget-admission/evidence service.

## Host contract and fail-closed behavior

- `NativeDistributionGuard` is lifecycle-only and can be reused by an
  existing evidence-bound route without a second numerical cache. Start
  a trusted query **after actual preparation at first distribution
  onset** with actual physical owner object, epoch and unique onset
  identity, exact query bytes/text, immutable `KnowledgeFrame.identity`,
  exact model generation reference and physical begin clock. The host
  must mint new identities at known boundaries and never reuse retired
  physical epochs. These are provenance assertions from the host, not
  independent authentication of physical hardware.
- `begin_distribution` accepts position0 at explicit start clock;
  thereafter position increments exactly and next begin clock equals
  prior verified actual end clock. `read_bridge` requires same exact
  pins, current position, and bridge call at actual begin clock. At most
  one numerical bridge access per distribution (all selected bridge
  pages together). `end_distribution` requires actual end clock plus
  exact contiguous physical frame tick IDs, and explicit
  `bridge_expected` flag. Known zero bridge distribution is legitimate
  (no bridge-selected pages); missing callback when expected, multiple,
  nested, unknown, skipped position, clock/frame gap are faults.
- Host must call `invalidate` immediately before rollback, training,
  unknown physical history, knowledge/read model rebind or change of
  source authority; `end_query` in finally. A fault clears the numerical
  session and blocks the *rest of that query*. No lazy rearm. Starting
  another query requires a distinct onset and fresh epoch after a
  fault/rollback. The guard checks the current and last invalidated epoch
  identities; it is not an unbounded token revocation registry, so host
  allocation of never-reused epochs remains necessary.
- When the same registered model is still current and inputs valid,
  lifecycle fault/disabled path returns exact strongest uncached
  `PreparedResonator.read(frame,g,trace=False)` for this numerical request;
  no stale numerical values are served. Stale model generation/structure
  or invalid input refuses explicitly. Rebind requires a new model/adapter.
  Session and fallback both verify current model structure. Numeric or
  observer exceptions close the session; no partial cache retained.
- One single writer/owner route. The host must provide actual frame IDs
  after real physical windows and invalidate on events; this guard cannot
  detect omitted physical events independently. Its output is a numerical
  hypothesis/resonance, **not permission to execute a physical read**.

## Real selected-page callback contract (for future HMT integration)

Existing `KernelReader.read_selected` already accepts a pure
`bridge_read(frame, normalized_bridge_g)` callback and performs the
same page selection/normalization/rescaling arithmetic in all paths.
Host pseudocode around *its existing actual physical callbacks*:

```python
model = PreparedModelHandle(reader.prepared, serial=reader_revision)
adapter = NativePreparedBridgeAdapter(model, enabled=True, payload_cap=96)
# Actual first distribution clock is observed after trusted query prep.
pin = dict(owner=core, physical_epoch=host_physical_epoch,
           onset=host_unique_query_onset, query=actual_prompt,
           frame=KnowledgeFrame(source_frame.h), generation=model.generation)
adapter.begin_query(**pin, tick=first_distribution_clock)
try:
    # For each actual native distribution — not a synthetic loop of steps:
    adapter.begin_distribution(**pin, position=actual_position,
                               tick=actual_begin_clock)
    callback = adapter.callback(
        **{k: v for k, v in pin.items() if k != "frame"},
        position=actual_position, tick=actual_begin_clock)
    resonance, idx, g, work = reader.read_selected(
        source_frame, current_selected_pages, current_zap_weights,
        bridge_read=callback)
    # Existing host physical computation consumes `resonance` as before;
    # it still runs and produces the actual returned physical frames.
    adapter.end_distribution(**pin, position=actual_position,
        tick_after=actual_end_clock,
        physical_frame_ticks=[int(f.tick_id) for f in actual_returned_frames],
        bridge_expected=any(int(i) in reader.bridge_pages and float(w) > 0
                            for i, w in zip(idx, g)))
finally:
    adapter.end_query()
# Any host rollback/training/rebind callback invalidates immediately;
# if numerical generation changed, construct a new explicit adapter.
```

This callback is exercised against real `KernelReader` arithmetic in
unit tests and archived numerical replay. Native integration remains
opt-in and unmerged, not an installed HMT port.

### Evidence-bound `HKBQueryLease` is a different authority path

`HKBQueryLease` already owns exact page-only `PreparedSession`, fresh
`KnowledgeBody.interact`, bound FIT/CAL dependency/owner/Atlas validation,
model-generation pinning, known cadence and conservative WorkBudget
admission. It provides exact allowed uncached fallback and refuses stale
factual/model authority. **Do not wrap its numerical session in another
PreparedSession.** Instead compose `NativeDistributionGuard(lease.invalidate)`
with the host's actual query/position/physical-frame callbacks and use
`lease.read` as the sole numeric/evidence-bound path. On guard failure
invalidate the HKB lease and use only its own authority-admitted uncached
fallback/refusal; never direct numerical fallback around evidence checks.
For a known fixed bridge cadence, its `stride` must match actual host
clock provenance; if bridge gaps vary, let that lease safely refuse
and fall back, no mid-query rearm. This new adapter is solely for the
existing native prepared reader **without** the separate bound HKB
authority; it does not duplicate or replace that authority.

## Detached actual archived lifecycle/numeric replay

Reconstructed the exact frozen hybrid source FIT reader for owners
13843/13853 using VSA source encoding only; source physical clock stayed
unchanged, no native simulation, no load or training of native W. Exact
archive source/codebook pins, model content digest and every memory page
hash matched. Replayed actual stable-mask and controlled changing-mask
archive distribution clocks, positions, physical frame IDs, selected
pages/g and actual rollback events into the direct adapter. Every
current full `KernelReader` resonance equals the strongest uncached
reader AND the archived full resonance bytes. Each numerical bridge
output equals exact uncached `PreparedResonator` bytes and archived
bridge output SHA; selected masks and hit/miss/work receipts match.

| Prior actual fixture | Cases | Distribution reads | Bridge reads | Explicit known no-bridge | Changed adjacent masks | Exact numeric full output | Page hit/miss | Rollback payload zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable |24|72|66|6|0|72/72|50/25|24/24|
| Changing |12|35|35|0|23|35/35|23/47|12/12|
| Total |36|107|101|6|23|107/107|73/72|36/36|

**Zero newly executed physical ticks.** This is detached replay of
previous actual physical provenance, not another native run or a
new timing/quality result. No physical score replay is used as a cache
input. Previous physical parity remains independently documented in
native query session/controlled mask reports. Archived actual rollback
callbacks were observed after the complete distribution chain in these
fixtures; they clear the cache before ending each replay query.

12/12 detached tests pass: changing g/masks, known skipped bridge,
missing expected bridge, multiple/outside/wrong-clock reads,
position/clock/frame provenance faults, rollback/training/unknown
history, wrong owner/epoch/onset/query/frame, model generation/structure
revision refusal, no trusted onset/default disabled, malformed g,
observer failure, stale callback reuse, exact real KernelReader callback,
and lifecycle-only guard composition. No new native ticks or publication.
Artifact: `native_bridge_adapter_replay_evidence.json.xz` and summary,
`native_bridge_adapter_contracts.json` SHA pins/test log.
