# V44 — identity receipt validation at exact detached main pin

02:05–02:07 UTC. Main 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f,
no tracked source diff, only staged research tools; reproduction via
`python tools/probes/main_requalification/stage_dht.py <clean detached main>`.
Eight focused main tests (packed/vector/window), three research
window tests. Native source and runtime untouched.

Rather than re-hash all canonical fields for every read window,
make a conservative proof from immutable role, bound, salience,
canonical source tuples after initial strict validation. Reference
identity proves unchanged value only within the same process;
equal-value replacement intentionally refuses. Each verification
still scans actual live bucket memberships and checks every
canonical receipt. No zero-cost guard, no concurrent write lock,
no ABA protection, no native activation. Fresh main owners 1024/
4096 live DHT after64 evictions each, 5,250 actual native local
steps including two new writes. 192/192 full scalar/packed/vector
top ID, score, hit parity. New writes invalidate both guards.
At .10 cue perturbation native top1/top5 2/2 and 2/2 vs full
11/15 and12/14 (32 queries per size). At .35 both arms1/1
on both panels. Exact cues32/32. Real native DHT source,
no language fluency claim.

| N | full strict validation start/end ms | identity check start/end ms | full strict cycle incl build 96q ms | identity cycle incl prepare 96q ms | native 96q ms |
|---:|---:|---:|---:|---:|---:|
|1024|37.9/36.4|2.58/2.01|143|116|48|
|4096|158.6/159.3|11.69/14.25|567|452|311|

Validation check ~11–18x faster, but initial proof construction
still required a separate full scan; overall still slower.
Additional references/Python memory overhead excluded from vector
payload bytes. Next V45 fuse first canonical validation, vector
compilation and immutable receipt capture into one validated
single-threaded window; measure actual end-to-end.
