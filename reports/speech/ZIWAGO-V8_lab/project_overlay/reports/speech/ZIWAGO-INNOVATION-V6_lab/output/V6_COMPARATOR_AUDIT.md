# V6 comparator intervention: static causal-boundary audit

**Result:** code boundary is internally consistent for the registered diagnostic. This is not a model result; no forward was executed for this audit.

## Exact intervention

The disposable `neuron.diff` calls `v6_comparator.before(self, theta_eff)` immediately after the native effective threshold is calculated. Only the value supplied to the spike comparator and the matching raw-supra diagnostic use the returned test threshold. The native `theta_eff` / `threshold_eff` remain the values used by the rest of the neuron update and threshold adaptation. `v6_comparator.after(self, s)` runs after the metabolic latch so the captured emitted raster reflects the actual output.

For every observed cell and physical tick, the observer records membrane `v`, native `theta`, tested `theta`, refractory state, metabolic down mask before/after, and emitted spike. Its independent identity is:

```text
emitted == (v > tested_theta) & (refractory <= 0) & not down_phase
```

The sidecar raises on shape/nonfinite discrepancies, missing/duplicate zones, skipped ticks, nested episodes, or incomplete comparators. It binds by object identity to the two actual pyramidal pools. The observer is context-local and scoped to one sequence; the V6 route clears the episode on both normal and exceptional exit.

**Do not confuse an all-zero raster with a missing zone callback.** If a tracked zone executes its comparator path but emits no spikes, `Episode.start/finish` still records the naturally observed all-zero `emitted` vector for that zone and tick. No event is synthesized. If routing does not visit a tracked zone at all, `Episode.tick` raises `missing comparator or zone`; the route records the actually observed and expected zone IDs in `sparse_ticks`, abandons that comparator episode, and marks the first response window ineligible. It does not create a sidecar row for the unvisited zone. Thus `sparse_ticks` means incomplete zone evaluation/callback coverage, not sparse neural firing. A model run must report both callback coverage and per-zone emitted spike counts to distinguish these cases.

## First-divergence condition

The static source-use audit finds the comparator-dependent `refractory_dwell_raw_supra` is read only in the optional measurement summary (`ziwago/core/neuron.py`, lines 531–556 in the pinned source); it is not fed back into a membrane, refractory, homeostatic, chemical, or learning update. `threshold_eff` stays native. By contrast, the actual emitted `s` is used downstream by calcium, energy and local error (lines 523–530 and 600–608). Therefore a replay can project the intervention only up to the first cell/tick where `s` differs; it must stop there because subsequent state would diverge. This is a static causal-boundary finding, not evidence that an intervention reaches a spike in the organism.

## Time alignment

The first two real ticks of `prepare_query` are stored as prep margins `k=-2,-1`. The third observed physical tick is response `k=0`. Thereafter the first `k` with a non-refractory cell within the fixed 0.5 mV band sets the onset; this decision uses the unmodified baseline margin before the current candidate shift. The intervention lasts at most eight ticks and is clipped to the first response window. The route marks replay eligibility only when the expected 19 physical ticks (2 prep + 17 response) and 38 zone-sidecar rows are present; shorter windows are retained and explicitly marked ineligible. Observed zero-spike rasters remain genuine rows; missing routed-zone callbacks are recorded as incomplete coverage and are never zero-filled.

## Provenance

- `Ziwago_V6/neuron.diff`: `def8be0a2d5b9ffd89c10803608356a3f76180d0bdde41f77c6b24b1a020297a`
- `Ziwago_V6/comparator.py`: `b23e90bf893eed19ccb27f80d4602412c928e3d53b310d3653d347299dc59290`
- Disposable overlay `neuron.py`: `4ce37444da884bd2eb3e36c8360a9642b423875f37788343395b6a322bed3562` (matches runner pin)
- Disposable overlay `v6_comparator.py` matches the packaged comparator byte-for-byte.

The existing V6 contract suite covers mismatch rejection and comparator-context cleanup; **41/41** current tests pass. Production `ziwago/core/neuron.py`, physiology, weights and checkpoints are unchanged. Physical efficacy, causal firing changes and useful language output remain untested until a protected model run.


## Active P validation — 2026-12-11 11:40 UTC

Six full active TRAIN captures were compared to matched native comparator sidecars. The packaged `replay.episode()` first-divergence prediction matched the live changed emitted raster at the same tick, zone, and cell list in 144/144 seed×arm×prompt comparisons. Null predictions also matched observed nulls. This validates the first event boundary and the lab comparator; it does not establish language benefit or justify a post-event counterfactual. Exact records and trace hashes: `v6_active_p_audit_v2.json`.
