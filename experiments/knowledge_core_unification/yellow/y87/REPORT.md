# Y87: exact existing raw versus published archive, no duplicate disk
Y82 selective exact extraction can restore one native raw run.
Y87 verify-existing selects the same bounded index/catalog,
reconstructs actual canonical JSONL records and checks each by
direct byte comparison to the already-existing raw, full selected
raw SHA/size/row/reference inventory and each binary blob SHA.
No duplicate raw output, no deletion, no overwrite. Whole-cohort
validation remains the original Y42 audit (this verifies only
selected existing data, not unselected contents).
Four tests exact existing raw and no extra file, wrong same-size
raw, wrong length, corrupt selected binary. All pass.

Actual original Y43 published 3779 control cohort archive:
risk raw574,759,365B 47,969 refs 5,542 rows, random562,374,655B
48,070 refs 5,535 rows; both direct byte-exact against existing
generated raw (1,137,134,020B total) without materializing another
raw. Original full archive qualified and preserved; no raw removed.
This supports safe recoverability checks before reclaiming redundant
generated staging copies if future compute disk pressure requires,
never prune unrecoverable evidence or active raw or projects.
