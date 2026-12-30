# V12b — exact passive native parity, timestamp-only metadata correction

V12 source/implementation frozen. Actual Flat trainer explicitly adds
`observed_at = datetime.datetime.now(datetime.timezone.utc).isoformat()`
to observed training provenance (flat.py line 4380). The complete runtime
tree exported by Flat includes `core.language_memory_records` (flat.py
lines 1273–1307, 2059–2074); the raw digest is expected to differ across
wall times. Do not mask arithmetic state, RNG, phase or other telemetry.

V12b is a separate pinned runner. In passive bare vs observed parity
ONLY it computes an additional full-tree hash with the exact ordered
new native training ledger fields
`core.language_memory_records[i].observed_at` normalized, and ONLY
for the exact pristine 4-lesson probe whose pair IDs match the actual
native pair_credit receipts. All timestamp values must be valid
timezone UTC ISO strings; full original values and raw owner hashes
are retained. Copy is data-only (not live owner mutation).
Every other field in the complete snapshot, all provenance fields
apart from those timestamps, raw W, actual pair credit, actual ticks,
native update counts and both global+organism RNG hashes must match.
Any other mismatch -> stop and report. All later owner/W/tick
restorations use the original exact raw digest; phase witness unchanged.

2/2 tests PASS using the real runtime data fingerprint (synthetic
snapshot): timestamp-only replacement yields same extra parity hash;
mutation of W, response, RNG, an unrelated timestamp or malformed
path/ref cannot silently pass. Exact original V12 runtime/asset pins
and V12b source pin preflight PASS. Actual native owner not launched.

Use same V12 protocol & command but `run_acquisition_v12b.py` instead
of original runner; `--phase-witness-only` first. All V12 code prior
and main unchanged.
