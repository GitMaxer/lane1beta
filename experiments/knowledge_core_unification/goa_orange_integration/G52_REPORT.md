# G52 — exactly prepared current role refinement

Optional call-local engine: parse a repeated exact packet once, compute
canonical packet digest and the actual current HKB Frame wire digest/length
once per read, prepare immutable exact query simplex arrays, and track
observed role completeness incrementally. No source result lives across
calls; no authority shortcut, no score or read-order change, no altered
G51 recipe or output. Keep reference engine callable.

2 new tests: bitwise numeric parity on 516 weighted/masked rows (1/9/24/64
facets), and exact full dataclass parity on 3 controlled bodies ×4 read
policies including current revocation, same canonical shared subview
and same HKB call count. G51 focused suite 5/5 including these tests.

Independent 72 actual HKB panels (3 seeds, three adverse/base regimes,
8/32/64/128 candidates, full-fixed and best-first). 216/216 repeated paired
result objects equal, including frame hashes, packet identities, exact
bounds, read order, refusals, counts and recipe; 57,564 live HKB reads
charged over both engines. No HKB mutation. Prepared faster in 69/72
panel medians.

| Mode | median prepared speed vs reference |
|---|---:|
| Full direct / strong base | 1.46× |
| Full direct / hard | 1.49× |
| Full direct / misleading | 1.52× |
| Best-first / strong base | 1.56× |
| Best-first / hard | 1.54× |
| Best-first / misleading | 1.49× |

Range 0.76–2.86× under shared-host timing; not universally faster. G51
source calls and exact frame/packet bytes unchanged; numeric bound
matrices unchanged. Added prepared query arrays 393 B at 3×3 facets,
plus temporary packet parsing/hash/metadata references (not a measured
RSS bound). This is an exact engineering improvement, not evidence of
more semantic knowledge. Preserve explicit opt-in geometry and verify on
integration hardware before changing default.
