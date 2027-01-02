# GOA-Orange · CSA-08: canonical cold map capsule

**Status:** detached opt-in transport/recomputation recipe. Not a source
archive, factual authority, prepared in-process proof, or native execution
permission. A GOA map remains a temporary readout-neutral geometry over
independently authoritative HKB observations.

## Contract

CSA-01/07's exact source receipts outweigh numeric rank matrices. A cold
map capsule stores canonical **support query manifests only** (scoped
packet, requested facets, exact packet SHA and expected canonical HKB
frame SHA), FIT/CAL anchor identities and rank/policy configuration,
expected region, support, numeric-map and qualified-map SHA. It deliberately
does not store HKB frame bodies, copied observations, source receipt
bodies, factor matrices, target points or prepared numerical proof.
Canonical JSON bytes + SHA256 corruption check + bounded zlib6 envelope;
no claim of cryptographic source authentication. Duplicate/noncanonical
query or envelope bytes, trailing data and checksums fail closed.
No copied-fact restore API exists.

Cold restore accepts a **separate authoritative actual HKB owner** (may
be restored from its own authorized exact journal snapshot). Check
namespace, read every named support query through actual HKB reader,
compare exact expected frame SHA and support-region SHA, then run
independent FIT-group/CAL rank qualification again and compare all map
digests. Only then return a candidate partial map, with its source receipts
now reacquired from that current owner. No target-held queries entered.
Changed relevant support frames deny reconstruction; changes to unrelated
queries outside the declared map support do not. Any requested projection
after restore must still qualify its own exact current HKB source path.
Prepared in-process proof is not serialized and must be obtained again
from the actual restored owner. A capsule's checksum is not authorization.

## Equal compressed baseline and detached subprocess A/B

Run `OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_cross_space_capsule`.
36 controlled rank-limited worlds: 3 seeds × widths 6→4, 8→12, 64→64,
64→128 × FIT/CAL counts 12/4, 24/8, 48/16. Actual HKB code and synthetic
declared source groups. Large charts deliberately have low intrinsic
support; transport stress, not measured physical/language advantage.
Each compares canonical JSON + identical SHA envelope + zlib6:
- Manifest-only capsule.
- **Minimal full receipt**: same manifest plus unique canonical exact HKB
  Frame bodies, no duplicated geometry/factor copies. Strong smaller
  comparison, still contains copied receipt information.
- Full numeric receipt: same minimal receipt archive plus exact P/Q/origin.

Each detached subprocess restores the HKB owner separately from its own
authoritative snapshot, and reads/recomputes using only the capsule.
Numeric, support, and qualified map digest exact: **36/36 independent
processes**, 2,688 support queries re-read per pass across all panels.
72/72 lifecycle checks unrelated support scope preserved/relevant CAL
source revoked → restore refused. No HKB write during capsule dump/restore.
The separate HKB owner snapshot is **not included in either carrier byte
comparison**, because both approaches require the same authoritative owner.

| Source→target width | Median capsule B | Same-compression minimal receipt B | Full numeric receipt B | Median receipt / capsule | Median exact in-owner restore | Median detached process including owner restore/startup |
|---|---:|---:|---:|---:|---:|---:|
| 6→4 | 7,712 | 29,989 | 30,354 | 3.89× | .077s | .449s |
| 8→12 | 7,739 | 36,159 | 36,842 | 4.67× | .072s | .710s |
| 64→64 | 8,113 | 95,470 | 99,078 | 11.75× | .356s | 1.147s |
| 64→128 | 8,104 | 128,637 | 134,207 | 15.87× | .249s | .992s |

All map qualification and recalculation remain exact; no target data
compression substitutes for a factual source. Ratio range 3.45–16.82×
vs equally compressed minimal full-Frame archive. Largest measured
64→128 / 48 FIT+16 CAL: 15,255 B capsule vs 256,370 B minimal receipt
archive (262,020 B full numeric); separate actual HKB snapshot 214,474 B.
Restore re-read128 support queries, exact detached ~2.04s; numeric rank2
map 4,096 B and **126 unknown target axes**, not hidden full geometry.
Small capsule size stays approximately stable at fixed anchor count
because query SHA manifests replace increasing facet receipt bodies.
This is a storage/transport win, not a read/latency claim: restoration
recomputes numeric map and reads actual support. A full copied receipt
archive likewise could not lawfully replace current HKB qualification.

## Tests

`OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_cross_space_capsule -v`

Tests: deterministic canonical capsule, no frame or numeric copies,
exact cold own-snapshot reconstruction and fresh held-source projection,
separate worker process, independent namespace refusal, unchanged
unrelated source scope, relevant support mutation stale, forged expected
map/frame/query digest, checksum/truncation/trailing bytes/noncanonical
JSON, illegal authority, and explicit refusal of full receipt archive
as a capsule. Current owner journal bytes identical across all cold
restore operations prior to test-only authored lifecycle revocations.
No prepared proof in manifest, no native decoder or graph changes.
