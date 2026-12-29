# CAM Phase CXXXVIII — exact grouped canonical JSON owner fingerprint

**Status:** explicit experimental fingerprint implementation
streamed_grouped. Same versioned v2 SHA, same data fields, order,
types, domain prefix and both full owner boundary checks. No change
to existing buffered/streamed defaults, no native live or concurrent
admission, G3, CUDA, or release claim.

## Localization and research

CXXXVII measured ~1.4s per 9600-owner fingerprint. Native short
queries paid the full entry and exit hashes. Existing streamed
codec emits thousands of individually encoded fragments;
CPU overhead includes JSON calls and recursive boxing.

Motivation: Python [JSON exact options](https://docs.python.org/3.10/library/json.html),
[hashlib incremental update](https://docs.python.org/3.10/library/hashlib.html)
and [RFC 8785](https://www.rfc-editor.org/rfc/rfc8785.html) on the
importance of a canonical representation for repeatable hashes.
Our typed ordered native v2 stream is **not** RFC8785/JCS; no new
canonical scheme or cross-scheme substitution.

## Mechanism

Batch many ordered input tree children or dictionary pairs into one
bounded group and call existing strict JSON encoder once. Remove
the group's outer array brackets, joining the same comma-delimited
children in the original order. Recursively emit children larger
than the node budget. For flat primitive sequences, reuse the exact
primitive values and their container tag, avoiding recursive
boxing; size lower bound permits early bailout of large subtrees.
Input-node budget defaults 8192; special scalar strings and sorted
native integer sets may need their own memory, so it is not a
strict byte or RSS cap. No mutable memo or untrusted reuse of any
previous fingerprint. Explicit grouped mode available in closed
read and write operations; every boundary rehashes the entire
owner with the same digest, source pin and exact owner guards.

## Protocol

* Fresh acquired physical fixtures seeds2131/8 and2137/32, 392
  acquisition ticks; separately labeled synthetic input native
  storage scales 2141/256/1024/4096/9600 and2143/9600.
* 63 timed fingerprints (three implementations, three alternating
  reps, seven owners) all same SHA as buffered reference. Actual
  byte identity at three chunk limits64/257/8192 on both acquired
  small fixtures; tests cover nested tags, Unicode, signed zero,
  booleans, integer sets, invalid nonfinite/unsupported data.
* Compare original streamed and grouped with both native and same
  mixed CSR kernels, prefixes Q1/Q16/Q128, two balanced reps,
  identical exact query outputs and owner. 8120 timed initial
  query pairs. Four fresh copy mutation controls (32,1024, each
  9600), eight native writes and evictions per implementation,
  exact resulting state and digest, four stale-owner pin rejection
  checks, 128 post-write native query pairs; 8248 pairs overall.
* Full closure cost includes source and both owner boundary pins.
  No external initial fingerprint added to these read timings;
  this isolates the incremental hash implementation within the
  same exact closure.
* Python allocation peaks measured separately using tracemalloc
  (not OS RSS, tensor memory or VRAM). Owner byte size unchanged.
* Frozen runtime source SHA256
  89a6a9a1473a436f22410a1518ade26d1748f3fad65d37f0b7f272587dcd87d1.
  Uncompressed archive SHA256
  cedf9ca0633895342098d65ca47e658d3539e802324d81e531ee921085bb6753.
  Independent audit validates exact hash receipts, all output
  hashes, paired ABI/counters, mutation equivalence receipt,
  stale-owner controls, timing arithmetic.

## Dedicated fingerprint

| Load/seed | Buffered median ms | Streamed ms | Grouped ms | Paired speed ratio |
|---|---:|---:|---:|---:|
|8/2131|.619|.786|.619|1.282x|
|32/2137|3.08|5.07|3.74|1.354x|
|256/2141|19.68|41.77|38.08|1.073x|
|1024/2141|86.66|132.47|107.69|1.215x|
|4096/2141|632.15|533.86|370.94|1.435x|
|9600/2141|1584.87|1256.10|966.01|1.325x|
|9600/2143|1485.91|1272.31|929.73|1.357x|

Paired ratio not necessarily ratio of displayed medians. At 9600,
streamed 136,783 chunks become 1077 and 1079 (−99.21% chunk calls),
while canonical bytes stay exactly 18,455,559 / 18,456,910.
Allocation peak: old streamed 468,480/468,432 vs grouped
798,788/799,732 bytes (+70.5–70.7%), still under 0.8 MB and
buffered ~101.7–102.0 MB (−99.22% vs buffered).
Maximum emitted chunk at 9600 rises ~8 KB to 138 KB. This is
a real bounded working-memory/latency tradeoff, not universal loss.

## Same-mode full closed query speed (old streamed / grouped)

| Load/seed | Native Q1 | Native Q16 | Native Q128 | Mixed Q1 | Mixed Q16 | Mixed Q128 |
|---|---:|---:|---:|---:|---:|---:|
|8/2131|.997|.965|1.096|1.022|.899|.942|
|32/2137|.993|.977|1.013|.973|.997|1.038|
|256/2141|1.059|1.147|1.030|1.089|1.062|1.170|
|1024/2141|1.205|1.103|.981|1.031|1.248|1.305|
|4096/2141|1.380|1.166|1.050|1.381|1.364|.989|
|9600/2141|1.303|1.296|1.039|1.215|1.319|1.288|
|9600/2143|1.277|1.279|1.182|1.269|1.283|1.228|

At 9600, both Q1/Q16 native and mixed improve in both repetitions.
Q128 mixed 1.228–1.288x, both repeats; no blanket promise for all
loads. At load32 tiny closure overhead dominates.

## Exact mutation (combined write+16 mixed query)

| Load/seed | Complete speed ratio |
|---|---:|
|32/2137|.928x|
|1024/2141|1.079x|
|9600/2141|1.165x|
|9600/2143|1.256x|

One paired measurement per workload. Native writes/evictions,
post-write owner, old pin rejection and output match. At high load
removing encoding overhead yielded improvement even when owner
changes; no memo or weaker validation. This is additive scope,
not a multiplicative speed estimate with CXXXVII.

## Decision

Grouped stream is a promising narrow engineering candidate,
especially at 9600 where full cold closure improves 1.277–1.303x
(native) and memory remains sub-MB. Keep baseline default until
reviewed and further qualified, including independent machine
measurements. The next scientific phase tests genuinely new
paired physical observations to resolve source identity errors,
rather than adding more transformations of the same view.

## Verification

45 focused tests, 3704 curated CPU tests (8 skipped, 15 subtests)
and 1006 NightLab passed. Existing default unchanged.
