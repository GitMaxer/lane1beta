# Y118: direct verified split-archive panel retrieval without disk join

Existing Y23 split ZIP and Y42 native cohort archive retain
exact raw rows and binary blobs, but normal access materializes
a joined ZIP and possibly the full raw JSONL. New seekable
VerifiedParts validates each declared part size/SHA and whole
packed SHA by streaming, then maps ZIP offsets across open
part files; no joined ZIP, no restored raw file. Bounded read
64MiB, safe names/no symlink and bounded part count. Select
indexed catalog rows by actual panel tag, independently verify
selected typed binary marker lengths/SHA, reconstruct only each
requested panel in memory, compare full observed actual/score
fields to a second raw run. Full original archive had already
passed independent exact raw roundtrip; selected comparator
is not a new whole raw archive audit. Two tests cover cross-part
seek/ZIP reads and corruption rejection.

Actual use: Y72 stock3847 archived raw600,765,009B,
matched Y78 trust_dose original raw600,803,277B. No joined
archive (Y72 packed size from manifest) or duplicate raw
materialized; reconstructed only299,796,315 selected panel
bytes across 294 actual known/negative and current source
probe panels, 28,547 verified selected blob references.

All294/294 actual decision IDs, learned EOS, observed text,
physical read ticks and exact outcome bits identical. Exact
ranks/events/scoped fields36/294 each, actual/receipts100/294,
sidecar_after294/294; 49/463 actual full-vocab score bytes
identical, max score difference3.815e-6, not bitwise total
trajectory parity. Thus norm-matched trust-dose actual
native behavior reproduces stock throughout all observed
panels despite tiny score differences, whereas altered
trust direction gives37/72. This is a research evidence
access optimization and matched result, not live SNN speed
claim or runtime change.
