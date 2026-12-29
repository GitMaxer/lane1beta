# CAM CXXVI — versioned exact canonical DHT fingerprint

Explicit research fingerprint option on detached closed DHT copies only.
Default framed_v1 remains unchanged. No live or concurrent writer claim.

CXXV removes repeated global scans, but the complete owner pin dominates
large closed write time. Keep the exact ordered data-only type-tagged
tree, encode it as compact finite canonical UTF-8 JSON, then domain
separate SHA-256. The type tags preserve tuple/list/dict/set representation,
ordered dictionary pairs preserve key types and order, JSON primitives
preserve finite Python int/float/bool/str/null distinctions. Signed zeros,
subnormal and maximum finite binary64 values roundtrip to the original
framed digest. Nonfinite values and invalid Unicode fail closed in v2.
This scheme is explicitly versioned and is not RFC 8785 JCS; the latter
canonicalizes JSON and orders properties differently. See
[RFC 8785](https://www.rfc-editor.org/rfc/rfc8785.html) and
[Python JSON encoding](https://docs.python.org/3/library/json.html).
No full-model checkpoint digest replacement.

Frozen source `42b8d7614da7244d1b17d5a46a4ef044f1c8ab1428355cbb9e227ae7ec8293ce`.
Raw uncompressed SHA-256 `3a3897ab80ff2fdfa67689485c87df729328a2ad09151cdd14a4021bfb0f8092`.
Two fresh actual native acquisitions (1721 load8, 1723 load32, 386 native
acquisition ticks, 40 acquired addresses), four separately labeled
synthetic-input native DHT storage workloads (1727 load1024/4096/9600,
1733 load9600). For each, compare both indexed write modes with identical
operations, two alternating repeats. Whole native owner state equals
bitwise; framed digest on the v2 result equals framed native result;
v2 digest on framed result equals v2 result; JSON serialized tree parsed
back into typed freeze representation yields the original framed hash.
96 actual paired native direct/PPR query comparisons. Original physical
core unchanged. The independent audit validates saved receipt chains,
scheme identities, counts and timings. Numerical equality of both outputs
is asserted during actual execution. 552 distinct operations (2,208
actual detached native store/eviction calls across repeats and schemes).

| Load / seed | Old pin ms | New pin ms | Pin ratio | Old complete ms | New complete ms | Complete ratio |
|---|---:|---:|---:|---:|---:|---:|
| 8 / 1721 | 2.25 | 0.59 | 3.82× | 43.37 | 38.84 | 1.12× |
| 32 / 1723 | 9.52 | 2.60 | 3.66× | 75.03 | 55.39 | 1.36× |
| 1024 / 1727 | 327.95 | 110.07 | 3.08× | 1192.06 | 535.29 | 2.23× |
| 4096 / 1727 | 1439.44 | 577.85 | 2.50× | 4977.94 | 2305.99 | 2.16× |
| 9600 / 1727 | 3328.92 | 1582.14 | 2.10× | 11841.90 | 5710.53 | 2.07× |
| 9600 / 1733 | 3324.78 | 1516.43 | 2.19× | 12240.80 | 5779.48 | 2.12× |

Medians of two alternating single-thread CPU measurements; ratios are
paired medians. Inputs at 1024+ are synthetic scale, not physical organism
learning. Timed complete includes pin, clone, write loop and exit checks;
outside timing, independent cross-scheme receipt checks. No change to
kernel algorithm, no claim of whole-system acceleration. Peak Python
allocations measured separately via tracemalloc: at 9600, framed
79.37–79.38 MB, canonical JSON 101.68–101.89 MB (28% extra); at 1024
7.66→9.70 MB. Canonical full byte stream about 18.45 MB at 9600.
This is allocation peak, not RSS or VRAM. Larger memory requirement
is a real drawback. Next implement a byte-identical streaming v2 digest
with bounded chunked C encoding; it must reproduce the exact same SHA
with lower peak, not accept a weaker state commitment.

Verification: 39 focused, 3,623 curated CPU tests (8 skipped, 15 subtests),
1,006 NightLab passed, including archive receipt regression.
