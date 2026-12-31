# P134 — sealed append-only sense pages with calibration margin reserve

P133 hash splitting greatly improved 144-address read but rebuilt every
previous page, and 256D lost 1–2 protected previously correct keys.
Test append-only page IDs: never add unrelated cells to or remap a
previously sealed page; new address cohorts sorted by domain and
lexical ID, packed at most 8, original layout retained even after
revocation (tombstones). Compare P133 hash pages, stable cap8
and stable margin-reserve. For provisional only, require each qualified
cell's numerical winner match evidence, score ≥.75D and global
runner-up gap ≥.5D (read still same P124 .5D/.25D). If insufficient
reserve split provisional chunk deterministically in two; no tuning
or merging sealed pages. Future new global vocabulary may still
interfere, must refuse, never suppress new labels or table fallback.
Fixed θ and every old page's content remains identical unless the
actual source record changes. Measure page bytes, old numerical
retention, exact untouched page pins, targeted source conflict and revoke.
Compare all registered global sense labels on every numerical read.

Actual P133 fixture with exact source-qualified held roles,
2 controlled same seeds 10493/10499 and 2 fresh 10501/10507,
8→24→48 lexical ×3 domain. Width256/512D. 0 physical ticks.
Same authored opaque sense labels, not natural polysemy.
Gate for reserved: all previously correct reads retained, no wrong
acceptance, ≥95% coverage each stage, unchanged old page pins on
unrelated growth, local conflict/revocation, ≤ hash page signal
bytes at final load; report any extra storage if not. No native/default.
