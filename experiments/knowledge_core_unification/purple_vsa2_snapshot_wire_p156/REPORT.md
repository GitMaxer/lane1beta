# P156 — Durable cold snapshot restore: qualified prototype

Independent fresh actual source fixtures. Serialize source evidence, tombstones, sealed layout and pins only. Independent fitted grammar required; numerical M and sign-codebook regenerated. No raw checkpoint, raw source arrays, codebook, or winner cache published.

| Seed | State | Rev | Bytes | Serialize ms | Cold restore ms | Source decisions |
|---|---|---:|---:|---:|---:|---:|
|10653|alias-initial|0|158999|8.52|49.01|2|
|10653|alias-revoked|1|159030|7.76|50.18|2|
|10653|high-load-initial|0|195542|3.70|38.43|145|
|10653|appended|1|198752|3.43|57.73|145|
|10653|conflict|2|198875|3.22|38.92|145|
|10653|conflict-revoked|3|198836|3.34|49.25|145|
|10657|alias-initial|0|159019|2.81|18.21|2|
|10657|alias-revoked|1|159050|2.82|27.28|2|
|10657|high-load-initial|0|195558|5.24|55.79|145|
|10657|appended|1|198738|4.89|72.36|145|
|10657|conflict|2|198861|4.89|72.08|145|
|10657|conflict-revoked|3|198822|3.34|49.06|145|

Both seeds pass exact cold output, pin, page vector and codebook equality. Continuation after cold restore reproduces byte-identical conflict and revoke commits. 12 corruption/stale/foreign denials. Initial negative-control fixture accidentally used same grammar witnesses in both panels; corrected by independently fitting different actual source pairs, both seeds rerun from start, no candidate changes. Requires external trusted expected digest/pin and grammar; this is not tamper-proof without them. No physical ticks/default.
