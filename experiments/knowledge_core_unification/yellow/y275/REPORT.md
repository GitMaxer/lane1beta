# Y275 — lossless physical event-indexed archive

Y273 compressed mathematical geometry but deliberately did not claim exact native FP32 reconstruction. Y275 preserves original projected native FP32 bytes, exact physical clock indices and winner counts by omitting only silent frames that are **bitwise all positive zero**. A physically active frame is retained even if its projected vector is zero. Signed negative zero or nonzero on a silent frame is explicitly refused. Owner/encoder/source/witness metadata is bound in the archive and externally checked; SHA digests detect corrupt data, not proof of authenticity. Raw neural activity and source records are not deleted.

Actual 6 native captures Y268 + Y272, 840 trajectories, 6,816 ticks, 4,272 silent ticks (62.68%). **1,744,896 projected FP32 coordinates bitwise equal**, including random access to every original physical tick and dense round-trip. All 840 stale-owner attempts and 840 corrupted-payload attempts rejected. The proposed archive stores original physical winner counts and unchanged source metadata, a bounded sparse payload and dense/payload digests.

| Representation | Bytes across real captures |
|---|---:|
| Dense FP32 + same metadata and digests | 7,559,352 |
| Sparse native-event exact archive | 3,184,824 (−57.87%) |
| Dense baseline zlib-9 | 3,012,065 |
| Sparse archive zlib-9 | 2,976,415 (−1.18% vs dense zlib) |

The largest benefit is uncompressed physical event-indexed memory, where direct indexed access avoids whole-buffer decompression. Against strong compressed dense baseline, storage benefit is modest. No whole-organism performance claim; no source or raw state loss. Three unit tests including corrupt/state mismatch, signed-zero refusal and empty event payload. [Actual measured receipts](results.json), [archive](archive.py), [tests](test_archive.py).

This is detached candidate storage, not a new factual retrieval or gain mechanism. It preserves exact projected time history rather than treating silence as missing time.
