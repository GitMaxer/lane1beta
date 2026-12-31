# M287 — actual VSA role-binding trajectory memory, controlled against raw payload

Six fresh actor-separated panels,721 held recorded equal-window sequences. FIT actual HKB first/second/third horizon receipts share exact actor/time/original prior. Four isometric state vectors bound by independent bipolar role Hadamard products and bundled into one hypervector; query only prior role, choose nearest distinct actor sequence, unbind each future role and project back. CAL selects k=1/3/5/8; compare actual raw prior nearest-neighbor and bundle search with exact unbundled payload. All predicted values inferred, no source authority or native activation. Logical FP32 bytes only, excluding shared basis/role keys/receipt metadata; not RSS.

| Mode | joint held MSE | logical FP32 bytes/source |
|---|---:|---:|
| Raw KNN |.051568|752|
| Bound128 |.066028|512|
| Bound256 |.057926|1024|
| Bound512 |.053960|2048|
| Bound1024 |.052542|4096|
| Bound search + exact payload128 |.053257|1264|
| Bound search + exact payload256 |.051688|1776|
| Bound search + exact payload512 |.051017|2800|
| Bound search + exact payload1024 |.050962|4848|

Recursive source ridge model h1/h2/h3 .044152/.050289/.056130 vs raw KNN .042064/.052293/.060348. Bound128 reduces logical FP32 payload32%, at ~28% higher error; wider bundles use more storage without robust accuracy benefit. Retaining exact raw payload plus hypervector search gives only marginal numerical improvement with much more storage. Do not select as default storage; future compact bindings must preserve exact/granular provenance and beat raw compression at matched bytes. [KIT](https://doi.org/10.1089/big.2016.0028).
