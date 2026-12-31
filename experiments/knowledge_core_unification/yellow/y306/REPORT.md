# Y306 — batch independent currently qualified physical projection tickets

Y305's source-gated numerical read is safe, but repeatedly validating the same live HKB generation separately for independent small tickets can dominate the arithmetic. Group already issued tickets in one atomic read batch: check current archive and chart once at each boundary, validate every ticket, share rank-specific and dense-fallback matrix multiplications, preserve requested ordering and repeated ticket identity. If any stale/foreign ticket or source/epoch change occurs, no partial result is returned. Exact-zero and full-direct tickets preserve their own dense reference operation; no persistent source authorization cache. Each output retains its requested tolerance and explicit no-new-fact-authority flag.

Actual Y305 archive measurement: two physical owners, 16 independent source tickets × 4 observed event rows each per owner, 32,768 coordinates checked at 2e−6 requested tolerance, same independent rank decisions and max error vs direct 5.26e−7 / 2.98e−7. Two foreign batch tickets refused; prior full HKB withdrawal lifecycle repeated unchanged. Unit also exercises duplicate ticket order/identity, exact-zero reference, stale current generation refusal.

| Owner | Separate 16 ticket reads | Atomic batch of 16 | Strong single ticket for all requests |
|---|---:|---:|---:|
| 21911 | 3.031 ms | .347 ms | .232 ms |
| 21913 | 3.047 ms | .350 ms | .226 ms |

Ten alternating runs per owner: **8.74× / 8.70×** relative to separate independent authorized ticket reads, including current HKB validation. If all requests are known initially, one large ticket remains the stronger path (roughly 1.5× faster than batching existing tickets). This is a local read component optimization, not an organism-wide runtime claim or bypass of source freshness. No new ticks, new facts, runtime hook or native learning. [Receipt](results.json).
