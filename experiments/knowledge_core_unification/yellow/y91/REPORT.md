# Y91: bounded exact archive for larger native actual runs
Y72/Y78 four-phase current source read probes and full W capture
raise raw sizes beyond the original single receipt codec 450MiB
cap. Do not widen existing bounds. Use established Y42 cohort
(max 700MiB per member), Y23 <=42MiB parts. For a larger original
raw up to 900MiB, split only at original canonical JSONL record
boundaries into bounded named segments (max12, max700MiB each).
Stage all outputs; verify joined ZIP SHA, exact restored original
stream byte-for-byte, whole original SHA and length, ordered
per-segment SHA. Only then link archive, parts and exact original
receipt; never overwrite. Decoder reconstructs whole original
raw in recorded order after all segment and whole SHA checks.
Four focused tests exact single, segmented roundtrip, existing
destination refusal, record-limit refusal with no artifacts.
Actual Y72 original partial raw 70,163,308 bytes, forced 40MiB
record-aligned segmentation and roundtrip, exact whole raw SHA.
Native qualify scripts Y72/Y78/Y74/Y86 use bounded tool after
both independent actual receipts pass and exact raw SHA matches.
No actual native raw changed, no old source archive or codec cap
changed. This is archive tooling only.
