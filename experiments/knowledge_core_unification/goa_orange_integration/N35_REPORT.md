# N35 — prepared single-frame progressive source receipt

Opt-in N35 module implements G72 exact GQS1 wire and existing
PrecisionReceipt/ProgressiveReceipt dataclasses. Baseline remains
unchanged. Exact reference source b351963787f8e053b4fe4f2318e957f512aad208
(G72 ad6d5e8f0004f1d41608e4c8f413f0ba28effe0f). No native changes,
graph expansion or authority. Caller serializes explicit owner.

## Mechanism

Existing _CurrentFacetScope validates entire packet, explicit chart,
owner namespace and role before read. Prepared engine reads that
validated canonical packet exactly once, serializes the actual Frame
once, hashes its exact bytes and obtains the typed orientation from
the canonical Receipt. Existing _field checks source status, query,
anchor/identity and facet values using internally computed metadata;
nothing can be supplied by caller as precomputed source evidence.

Compose each nested precision wire with the same G70 encoder/decoder.
Reuse shared scope/query/anchor/identity/frame metadata, compute the
same per-prefix binding, then build exact G72 shared metadata and
payload. The individual G70 metadata lengths are identical because
all common fields match and each binding is exactly 64 canonical hex
bytes; repeated-whole-wire accounting computes one individual
metadata length, not 16 repeated serializations. Both shared and
individual metadata caps are preserved.

Prepared receiver uses the exact bounded GQS1 framing, validates
nested precision before read and compares the entire independently
reissued canonical wire. No parsed caller metadata is treated as
authority. Prepared/current state never leaves the call. Future
integration may consolidate the small duplicate framing/package
helper with reference to avoid drift; current experiment leaves both
implementations independent and tests byte-identical across them.

## Actual checks

3/3 focused prepared tests passed. 16-level reference calls
Frame.wire 34 times, prepared once; prepared _field and actual source
read also exactly once per issuer or cold receiver. Actual source
receipt, query/role/pins/frame digest and total byte accounting
match baseline and G70 individual receipts. Same-value revision,
changed metadata, historical cold snapshot relative qualification,
foreign namespace, wrong anchor, absent facet, alias, revocation
and malformed/over-cap inputs tested. A cold owner's exact receipt is
receiver-relative, not live-global authority or a native grant.

Three new independent owners per facet inventory (9/24/64), six
sources each, 2/8/16 asymmetric nested levels: **1,404/1,404 exact
individual receipts**, 162/162 exact shared wires and cold receiver
intervals. Owner bytes unchanged. Both engines use identical source
read counts and source/wire bytes. G70 separate exact comparison
excluded from timing. Baseline/prepared round-trip order alternated.
All 27 source/size/prefix strata faster in this CPU run.

| Prefix count | Aggregate elapsed speedup | Median stratum speedup |
|---:|---:|---:|
|2|1.74×|1.65×|
|8|2.23×|2.16×|
|16|2.48×|2.26×|

Combined aggregate 2.31×. Measurement includes actual issue and
cold verify, not a pure numeric kernel. Same durable compact wire
size and source I/O; no process RSS, energy, native response or
semantic claim. JSON contains all raw timing/byte/read totals.
