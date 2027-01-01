# Y82: selective exact native cohort restore
New offline archive reader, same Y42 cohort format. Read selected
run index; scan canonical bounded catalog, stage only referenced
rows; validate each selected binary content/length SHA and exact
full raw SHA/bytes/row/reference inventory. Safe atomic output,
no overwrite, structurally bounded all member names and manifests.
Does NOT validate unselected run contents or claim complete cohort
integrity; full original Y42 unpack remains required for promotion.
Useful for diagnostics while long cycles generate many large raw
files, and for recovering verified archived runs without materializing
other owners. No model runtime changes.

Actual verified archives, selected raw byte-identical to both
original raw and established full cohort restore:
- Y72 partial preflight three owners, total210,489,922B:
  selected70,163,308B; full restore2.458s vs selected .805s
  (3.05x isolated), 66.67% less restored raw disk.
  RSS20,424 vs20,704KiB; no memory reduction claim.
- Y64 complete two owners, total778,426,411B:
  selected stock385,794,372B; full7.785s vs selected3.960s
  (1.97x isolated), 50.44% less restored raw disk.
  RSS49,400 vs42,400KiB on this run. Selected exact37,915 binary
  references, 5,015/9,155 catalog rows staged.
Four focused tests exact selected, existing output refusal, invalid
name refusal, selected corrupt binary rejection with no artifact.
Timing single measured benchmark per cohort, not universal speed.
No raw deleted, both exact original archives preserved.
