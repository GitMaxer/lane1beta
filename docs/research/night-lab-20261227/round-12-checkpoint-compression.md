# R12 — full checkpoint byte transport: keyframes versus storage-aligned XOR

**Offline experiment only.** No production format, runtime state schema, tensor
digest, checkpoint or trainer is modified. Base `1c4a760c7f26fe6581be765cecfebda326ebfb00`.
Question: can repeated exact native history snapshots be transported more
compactly while retaining every byte, including the serialized metadata, RNG,
signed zero, NaN payload, tensor dtype, view and alias relationships? This is
not compression of sampled endpoints, and it does not lower live-copy or
GPU-resident rollback cost.

## Design

1. Capture the ordinary full reduced Flat runtime tree at every physical tick
   0–6 (two real CPU owners, seeds19/73, 3×64 and 4×128). Actual quiet inputs on
   ticks2/5, sleep request before tick4, random input elsewhere. Save using the
   existing PyTorch archive, retain original SHA256 and complete
   `data_sha256` independently.
2. Compare zlib level1/6 keyframes, naive file-offset XOR against immediate
   previous raw archive, and tensor-storage-payload XOR by same ZIP member name
   and equal byte length. The storage-aligned transform leaves all metadata,
   ZIP headers and directory untouched; no assumption that matching storage
   ordinal has semantic identity (byte XOR remains reversible even if ordinal
   refers to a different tensor). Missing/differently sized members stay raw.
3. An experimental 81-byte header pins mode, exact length, target raw SHA and
   parent raw SHA. Decode refuses missing/wrong parent, corrupt stream,
   truncated/trailing data and output beyond cap; then checks full target raw
   SHA. SHA is an integrity check, not an external sender signature. **Offline
   bounded 128 MiB prototype, not a streaming or G3 codec.** No external
   checkpoint deserialization. Locally generated archives loaded with
   `weights_only=True`, no code objects, then ordinary owner restore.
4. Actual 12 physical ticks total, 14 full snapshots; all reconstructed
   archive bytes equal, each has same full typed-data SHA; 14/14 full state
   roundtrips back into the same actual owner in reverse order exactly
   retained physical tick and complete SHA. No hidden or omitted fields.
   12 dedicated CPU tests pass: equal raw bytes across 3 modes×2 levels,
   alias object and view storage identity/offset, signed zero/NaN payload,
   wrong same-size parent, stream corruption/truncation/trailing data,
   corrupted target hash, bounded decompression and declared output size.
   These test the experiment, not an existing production bug.

## Measured storage including frame headers

| Native CPU fixture, 7 snapshots | Raw | zlib L1 keyframes | L1 storage-aligned delta chain incl. first key | L6 keyframes | L6 aligned incl. first key |
|---|---:|---:|---:|---:|---:|
| 3×64 | 23,945,856 | 8,388,608 | 6,133,182 | 8,029,947 | 5,804,259 |
| 4×128 | 73,807,882 | 17,763,107 | 13,124,750 | 16,567,928 | 12,084,019 |

Compared with already-compressed independent keyframes, aligned delta saves
26.9/26.1% (L1) or 27.7/27.1% (L6). Compared with raw standard archives,
3.90×/5.62× (L1), 4.13×/6.11× (L6). This is dataset-specific, not predicted
G3 savings. At tick1 aligned delta is slightly larger than independent
keyframe in both cases; selecting the smaller per tick would save roughly
27.0/26.3% on L1. Naive offset XOR **loses**: 6 post-initial records use
9,466,153 vs 7,249,792 key bytes (3×64 L1), and 19,643,913 vs 15,316,618
(4×128). Insertion of metadata shifts archive offsets, turning a small
change into byte noise. The late 4×128 transition to 252,865 bytes from
10,567,220 raw is an individual observed result, not typical or a bound.

## Process CPU cost (shared host, three repetitions per frame)

Median across 6 post-initial frames, encode / decode in milliseconds:

| Fixture | L1 key | L1 aligned | L6 key | L6 aligned |
|---|---:|---:|---:|---:|
| 3×64 | 70.83 / 20.43 | 67.93 / 28.63 | 120.52 / 22.92 | 160.96 / 51.26 |
| 4×128 | 267.36 / 74.18 | 184.55 / 70.16 | 504.11 / 76.20 | 327.69 / 83.82 |

Native capture, typed hash and uncompressed save independent medians:
10.18/42.65/119.07ms, 10.72/43.42/56.34ms respectively. Timings are
process CPU under simultaneous small research tasks, not end-to-end live
simulation/GPU wall performance. The prototype materializes whole raw
archives and XOR byte arrays; peak memory not measured, **not** acceptable
yet for a multi-GB G3. Decoding a chain needs the exact immediate predecessor;
avoid long failure/recovery chains using periodic independent keyframes and
a measured cost/byte model. Never replace the strict runtime-state digest
with compressed-file SHA (device/serialization/metadata identities differ).
No claim of crash-safe durable writes, authenticated distribution or
storage garbage collection. Storage alignment is exploratory: production
needs versioned bounded chunk map, maximum expansion, corruption/partial
writes, fsync/atomic rename, retention/rollback tests, and exact-G3
validation. Prefer independent compressed keyframes if random access or
recovery latency dominates.

Evidence: [all frame sizes/digests/timings](round-12-byte-delta.json).
Reproduce: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD:$PWD/tests python tools/probes/nightlab_round12_checkpoint_delta.py --output /tmp/r12-byte.json`.
The logical hashes are exact within each run; absolute SHA across process
instances need not match because some historical state still contains
process-local memory stamps. No weakened digest.

Primary literature / format references:
- [PyTorch serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization): storage sharing and ZIP64 storage members; the experiment aligns only payload ranges of uncompressed members.
- [Gorilla, VLDB 2015](https://www.vldb.org/pvldb/vol8/p1816-teller.pdf):
  float-bit XOR temporal storage idea. Our general archive transform is not
  the Gorilla codec; no numerical or floating-point normalization.
- [RFC1950](https://datatracker.ietf.org/doc/html/rfc1950): lossless
  byte-stream compression; frame adds exact length, parent/target SHA.

Rank E4 I4 C2 R0 = **14**, experiment only, not a candidate for main.
