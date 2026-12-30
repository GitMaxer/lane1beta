# HDC53 — same-source compact BPE compile archive, no learned state

Two fresh actual GPT-2 BPE source encoders, independently constructed same-seed receivers. Exact 50,257 rows/postings/normalized 64D vectors per seed, 12 actual full TDR reports and 100,514 derived initial SLL columns match exactly. Portable explicit little-endian archive, canonical typed header, SHA256 frame commitment (header+payload, digest appended), required external expected pin and exact current encoder source. Atomic no-overwrite export, CSR inverse reconstruction and finite vector checks. Corrupt/truncated, stale source and duplicate publication refused in unit tests. Integrity is not authentication; a caller must authorize expected pin/source. No learned W, source text, runtime checkpoint, native output or semantic permission serialized.

| Seed | Archive bytes | Cold compile | Export | Load/validation |
|---|---:|---:|---:|---:|
|9331|21,406,869|41.828s|1.152s|1.747s|
|9333|21,406,869|36.870s|1.057s|1.474s|

Loading same **exact** source compact index is ~23.95× and25.0× faster than cold compiler in these actual runs. Independent encoder initialization itself not included. Native source guard, packed-data SHA and exact CRC-style integrity are not a live synchronization contract. Final post-run hardening bounds the actual file read and fsyncs parent directory after publication; format unchanged, rerun unit tests; timing numbers refer to pre-hardening implementation. The archive is a strong cold-start research candidate for repeated identical source states, never reuse after encoder mutation or apply to trained W. HDC54 separately tests full Flat owner and actual physical parity of initial bundle. No production default.
