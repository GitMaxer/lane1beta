# CAM CXXV — closed indexed DHT write/eviction

Research only, explicit closed detached owner copy. No live writer,
concurrent mutation safety, G3, CUDA, or release claim.

## Mechanism and rationale

Native DHT storage validates next episode ID with a global maximum over
all resident IDs for each write, and eviction sweeps every concept posting
list even though the native owner keeps episode-to-concept links. On a
closed private copy, authenticate exact ordered owner/source and reciprocal
posting multiplicities once, verify monotonic allocator at each write,
use the existing reverse relation to remove only the evicted episode's
actual posting keys, and finish with complete reciprocal validation and
exact ordered state digest. No persistent new lookup index; no output
receives a partially written owner. Original source never mutated.
Missing/orphan/duplicate-inconsistent postings or stale allocator fail
closed; native ordinary/default behavior remains on its original path.
Duplicate concept tokens count by multiplicity, not a set-only invariant;
eviction preserves list order and the dict order of surviving keys.

The [PostgreSQL GIN reference](https://www.postgresql.org/docs/18/gin.html)
motivates exact key/posting relationships; [dynamic personalized PageRank
research](https://arxiv.org/abs/1603.07796) illustrates why graph updates
need maintained invariants. Here no approximate search, PPR, graph
normalization, relevance or ranking changed. This does not claim MVCC or
concurrent writer fencing: only the bounded internal closed sequence on a
new copy, with no arbitrary callbacks.

## Actual evaluation

Frozen runtime source `5c55ee8475c7dac977ef5e901ff9a94aad137a69d1ab33a38fb02203f43e137b`.
Raw uncompressed SHA-256 `4189562c904258684c8c62c373f933181ab21a323d4866b265236c3eb8bf4397`.
Three independent real native acquisitions (1667,1669,1693), 48 actual
source addresses at loads 8/32, 470 actual physical acquisition ticks
(excluding pilot exposure). Their actual codes, salience and concept
postings are reused for detached DHT writes; the subsequent calls are
not additional physiological training. Separate synthetic-input scale
stress at 256,1024,4096,9600 capacity, using actual native DHT store and
evict methods (no claim of semantic learning or full organism at scale).
One preregistered scale seed 1697; independent 1709 confirmation at 4096
and 9600 without changing method. 28,672 synthetic-input initial resident
stores, 816 distinct write operations across nine fixtures; AB/BA two
repeats per mode, 3,264 actual detached native write/eviction calls, 144
post-write paired direct/PPR query comparisons. Complete ordered owner
digests and actual native state equal for every comparison. Original
acquired core owner preserved. Independent audit reconstructs allocator,
eviction order, concept-posting review counters and receipt parity from
the actual inputs; exact whole-state equality is asserted during runtime.

## Timings

Single CPU thread, Torch 2.16.0+cpu. Each row is the paired median ratio
of two alternated runs, not ratio of unrelated medians. Kernel is the
actual native write loop; complete includes owner/source checks, cloning
and reciprocal validation. No whole model acceleration claim.

| Input | Load | Writes per batch | Native kernel ms | Indexed ms | Kernel ratio | Complete ratio |
|---|---:|---:|---:|---:|---:|---:|
| native 1667 | 8 | 8 | 0.972 | 1.010 | 0.964× | 0.979× |
| native 1669 | 32 | 32 | 7.292 | 7.102 | 1.027× | 1.008× |
| native 1693 | 8 | 8 | 0.972 | 0.941 | 1.034× | 0.969× |
| synthetic 1697 | 256 | 128 | 16.91 | 10.52 | 1.607× | 0.849× |
| synthetic 1697 | 1024 | 128 | 92.21 | 22.09 | 4.154× | 1.097× |
| synthetic 1697 | 4096 | 128 | 741.79 | 29.82 | 24.852× | 1.147× |
| synthetic 1697 | 9600 | 128 | 2208.87 | 36.53 | 60.747× | 1.179× |
| synthetic 1709 | 4096 | 128 | 693.14 | 28.90 | 23.979× | 1.108× |
| synthetic 1709 | 9600 | 128 | 2299.93 | 40.85 | 55.811× | 1.149× |

At 9600, per 128-write batch: global allocator ID entries examined
1,228,800 → 0 (excluding the identical boundary checks); full concept-key
reviews 1,236,992 → 256 (−99.9793%). This is concept-key review count,
not total posting element visits or a measured wall-time reduction.
The actual write loop improves 55.8–60.7× on two independent large
synthetic input fixtures. Complete bounded closure improves only 1.15–1.18×
(13.87–14.01 s → 11.88–12.07 s); small native and 256 stress have no
consistent end-to-end benefit. The complete owner digest/copy is the
dominant remaining cost.

## Decision and next research

Useful exact large-capacity closed write primitive, but do not activate
live/default or claim all storage improves 60×. Next optimize the same
boundary evidence without weakening it: versioned data-only ordered
fingerprint using a faster canonical serialization, compare exact owner
distinctions (including order, types and scalar values), peak memory,
complete batch cost, and verify identical native results against the
old SHA scheme. Separate fingerprint compatibility by explicit scheme.

## Verification

39 focused passed. Curated CPU workflow selection plus CAM tests:
3,611 passed, 8 skipped, 15 subtests passed. NightLab: 1,006 passed.
Archive audit test included. No change to ordinary native ranking or
default memory policy.
