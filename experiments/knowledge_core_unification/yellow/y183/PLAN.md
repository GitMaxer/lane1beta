# Y183 bounded research evidence inventory and reproducibility manifest
The autonomous cycle now spans >150 phase directories and many
large native archives. Make a deterministic evidence index of
tracked phase plans/reports/research, bounded per-file SHA256
manifest verification, exact archive receipts/unique raw digests,
and independent chain status. Avoid reading untracked, symlink
or escaping paths; defer large part hashing to existing exact
archive verification. List stale manifests specifically instead
of silently refreshing hashes; source code or report evolution
must be distinguished from unexpected artifact mismatch.
Count unique exact archive receipts (including failed/partial
preserved archives), NOT successful native outcomes. Native
chain/receipt PASS counts are artifact counts, not owner count.
No default/native/main/shared change. Export index with exact
Git HEAD and explicit scope for final review.
