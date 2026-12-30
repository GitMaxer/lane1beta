# Y42: exact cross-owner cohort archive
To avoid repeating hundreds of megabytes for matched native owners, share
exact transformed JSONL row identities and exact decoded binary fields
across a bounded cohort. Preserve each run's original ordered line sequence,
full raw SHA, row count, byte count and individual reference counts.
ZIP stores a canonical row catalog, fixed-width ordered per-run indices
and content-addressed blobs. Verified exact originals on extraction.
No model data interpretation, lossy compression, history rewrite, Git LFS,
or existing v1 archive change. Compatible with exact <=42 MiB part splitter.

Actual three independently audited Y36 seed3719 matched owners:
- 506,480,210 original bytes, 7,806 original rows / 2,620 exact unique rows.
- 42,853 binary refs; 19,335 sum of within-run unique blobs -> 9,841 shared.
- Separate v1 ZIPs 203,707,735 bytes; cohort v1 ZIP 97,316,587 bytes.
- **52.23% smaller than previous losslessly compressed archive**,
  80.79% reduction versus raw; 3/3 reconstructed exact byte comparison.
- 5 contract tests pass including corrupted blob, invalid index, extra
  member and noncanonical input; no partial verified output on rejection.
- Staging prevents partially verified publication. Bounds on individual
  run size, row/reference count, ZIP inventory, entry and catalog size.
  Per-run maximum 700 MiB permits larger Q10 experiments without changing
  old archive v1's 450 MiB boundary. This is storage efficiency, not
  whole-organism runtime speed.

Use new format for future matched native cohorts only after independent
native audits and full reconstructed SHA/cmp. Y36 will include the first
qualified cohort parts; benchmark receipts are in this report's directory.
