# G72 — call-local source-qualified progressive transcript
Given explicit nested precision requests for one typed candidate, read
actual current HKB frame once (not once per prefix). Produce same G70
coordinate packets/source proofs as separate issue, share provenance
once in a canonical bounded transcript, retain sequence/order and
per-prefix frame binding. Independent receiver must re-read actual
frame once and reconstruct all requested prefixes; no detached
authority, no persistent lease, no claim of concurrent snapshot.
Strictly monotone precision, max16 prefixes, exact canonical padding,
no missing-facet positive request, fail whole batch before emission
if any invalid prefix. Compare repeated G70 issue/verify calls and
whole receipt bytes, same prefix count/precision/actual geometry.
Test canonical aliases, clone, same-value revision, unknown source,
tamper/reorder, budgets, owner unchanged. User-directed additional
reading can use this transport only inside a single serialized
current-source transaction; no native activation or graph search.
