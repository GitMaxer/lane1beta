# Y124 independently qualified matched-cohort archive publication
Y42 already supports exact cross-owner binary/row deduplication
(52.23% smaller than separate archives on matched actual Y36).
Y91 bounded per-original receipt and Y118 verified seekable split ZIP
are qualified. Reuse these unchanged, integrate cohort-level
publication for Y117 and future complete Y116 cohorts: validate each
original's independent actual audit SHA and exact accepted statuses,
pack all bounded original raw streams once, split, validate full
packed hash, read split ZIP directly through VerifiedParts and use
existing strict Y42 decoder. Full byte-for-byte compare each restored
original; publish common parts and one existing-compatible Y91 receipt
per original only after all checks. No join ZIP copy. Do not overwrite
prior evidence, no history rewrite or widening decoder bounds.
Stage and roll back publication links on failure; bounded 1800MiB
combined original size, original 700MiB per member. Tests for exact
roundtrip/Y91 restore, audit mismatch, duplicate names, no overwrite.
