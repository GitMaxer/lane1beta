# G57 — exact call-local parse and current frame metadata union

Optional batch engine shares pure raw-byte→canonical Query parse and
packet SHA across plans; actual current Frame wire SHA/length and
directional role metadata acquired only after the actual source read.
No plan bypasses scope, expected identity, status, role, source, recipe or
budget checks; no cross-call cache or external authority. Each entire
batch result object, including logical/actual counters, unchanged.
2 new tests and 18 focused including exact mixed-engine output, wrong
expected identity local, fresh query revision, all-plan preflight.

48 actual current HKB panels (3 fresh seeds×2 candidate sizes×4 query
counts×2 read policies), 144/144 exact paired batch objects, including
separately instrumented parse/wire diagnostics. No HKB mutation.

| Query count / policy | Reference→prepared Query.parse | Frame.wire | Median CPU speed |
|---|---:|---:|---:|
| 1 / fixed | 756→756 | 756→378 | 1.06× |
| 1 / lazy | 528→528 | 300→150 | 1.05× |
| 4 / fixed | 1,944→864 | 1,944→432 | 1.68× |
| 4 / lazy | 1,748→668 | 836→236 | 1.77× |
| 8 / fixed | 3,528→1,008 | 3,528→504 | 2.30× |
| 8 / lazy | 3,370→850 | 1,546→346 | 1.75× |
| 16 / fixed | 6,696→1,296 | 6,696→648 | 2.31× |
| 16 / lazy | 6,596→1,196 | 2,948→548 | 1.95× |

42/48 paired panel medians faster (mostly shared scopes); source actual
reads unchanged. Largest preflight canonical wire inventory in this
test 72,804 B plus hash and typed role metadata; extra current frame
digest+length proxy 10,368 B max, not RSS. Counts are separate
instrumentation, wall times uninstrumented, shared-host. For one query
little average gain; keep reference default, prepared union strong
opt-in on repeated local scopes. No semantic/native authority.
