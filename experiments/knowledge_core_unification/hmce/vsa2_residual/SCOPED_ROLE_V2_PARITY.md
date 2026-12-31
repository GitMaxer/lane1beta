# Scoped orientation bank v2 restore parity through actual joint reader

The v1 scoped joint qualification remains unchanged. This replay uses the
exact v2 bank source SHA256 c13fb9136a9af13bc20080a69e95edc0502ad7bc23cee45aa0c0a0d1a98a665d
and updated helper source 6072e750c81f83746a24f17de6be9436323a68147c600d7e4f576d8d87bd4aaa.
Before each actual native source read panel, restore the immutable bank
snapshot with expected digest and verify restored digest and every context
model pin. Both qualified and empty same-marker-veto banks are restored.

Same seeds 8323/8339 and actual source fixtures as v1 (integrity parity,
not additional independent samples). Every producer pair/model/anchor
digest, scope status, calibration coverage, exact by retention, source
bridge status count, source orientation, downstream held vectors and
composition counters, unknown-context and same-marker stress counters
are exactly equal to v1 when excluding only aggregate bank snapshot pins.
The bank digest legitimately differs by the versioned snapshot content.
Pure direct receipt/bank/model bridge regression also passes on v2.

The replay was independently repeated using the actual staged v2 source
and the added runner `--restore` flag: the entire result JSON matched
byte-for-byte. No new physical learning, role-parser, semantic-context
qualification or authority claim. Same-marker false admissions still
require an upstream predicate qualifier. No thresholds changed.

Reproduce on v2:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.hmce.vsa2_residual.scoped_role_joint_benchmark --root . --assets /path/to/asset_root --seeds 8323 8339 --restore
```
