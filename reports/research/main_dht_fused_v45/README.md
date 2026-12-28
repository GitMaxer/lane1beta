# V45 — fused checked immutable DHT read window on exact main

02:07–02:08 UTC, native main pin 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f.
Stage script V44 now also stages V45. Single initial exact full
value scan: save immutable native receipt references before compile,
compile vector snapshot and exact digest, check all live identity
and bucket membership after, close with repeat identity scan.
No write lock or ABA/concurrent protection; only synchronous,
single-owner detached experimental windows, no live permit.
Four research and nine detached exact-main tests passed.
Actual native 1024/4096 DHT resident memories,64 evictions each,
5250 local physical steps incl subsequent real writer. 192/192
full ranking exact vs scalar+packed+separate vector; no old ID.
Stale old receipt refused by both guards. New independent seeds.

96-query costs (ms), incl all declared build/guard operations:
| resident N | native approximate | strict full vector | separate identity proof | fused checked vector |
|---:|---:|---:|---:|---:|
|1024|44.4|139.8|113.2|74.3|
|4096|309.9|564.8|466.7|285.9|

Only the larger panel reaches modest end-to-end benefit (~1.08x)
over approximate LSH, while recovering more target IDs on
moderate noise (top1/top5 native1/2 vs full11/15 out of32).
1024 remains slower, moderate noise1/3 vs15/19. At high noise
both fail almost entirely. Full scan and native LSH use different
retrieval semantics; no exact native LSH replacement claim.
Timings one CPU panel, actual fresh native data protocol; no
hardware energy or whole-organism performance claim. Snapshot
80 bytes/episode plus references and transient arrays. Main tracked
diff empty. Need independent multi-size crossover and real recall
consumer matching, rollback barrier before production.
