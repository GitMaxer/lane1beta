# Integrated package audit

Original stage compact checker SHA256 `bdb1188914e2fecefb9ba39419d1a672650f9ccb6ca446e73db887227915c285`. Integrated variant reads the repository root passed as argv[1] and writes JSON to stdout. Original archived inventory is gzip-compressed (decompress and verify with `INVENTORY_SHA256.txt`). `SELECTED_SHA256SUMS` retains the stage manifest, whose `selected/` prefix is stripped to refer to the current repository paths. Agent-local pytest warning logs are not imported. Verified 44/44 tests as described in REPORT.md. All source and raw receipt pins remain intact.

`python experiments/knowledge_core_unification/wave11_cam_audit/compact_check.py . > /tmp/compact-check.json`
