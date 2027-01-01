# A19 · Actual Blue C/HMT common-source role geometry comparison

Exact pinned Blue geometry.py (commit 6bac45cd84adcdad6d9e2420f44b452a5c1ae3c2,
SHA256 27e715f1a417bd7470c7cb709f1e3d56f4b2a440d2df339d37dcb430366bf878)
loaded as independent comparator, unchanged executable Blue ingress.
Real UD English EWT/GUM/PUD test corpus r2.18 single active nsubj+VERB+obj
triples, three distinct leading-space single-BPE tokens. Roles provided
by UD annotations, NOT learned syntax. Three fresh native VSA encoder
seeds8401..8403, full 50,257 GPT2 vocabulary each; exact canonical address
spotcheck 256 ×3, source generation unchanged. All arms get same normalized
actual HMT64 constituent geometry and same observed triple.

Blue embedded (phase shifts), external (signed permutation), factorized
(24/24/16 QR) exactly imported. Local proposed uses bare 12/12/8
orthogonal harmonic plane slices (24/24/16), hybrid 3×16 local +
16D shared role-bound phase bridge (fixed local/bridge .8/.2 cleanup).
Same 64D persistent input, not a classifier or full Blue page reader.
9 corpus/seed panels ×96 triples×3 roles =2592 exact candidates.
| mode | strict top1 full vocabulary | unchanged coordinates on subject/object swap |
|---|---:|---:|
|Blue embedded|2183/2592|0|
|Blue external|2137/2592|0|
|Blue factorized|2592/2592|20736|
|local harmonic|2592/2592|20736|
|hybrid|2592/2592|13824|

No superiority over Blue C factorized. Local/hybrid much smaller chart
metadata (32 selected int64 plane IDs =256B, hybrid adds role phase shifts;
Blue projection matrices32768B FP64, all fixed/generated constants
separately counted). Bare observed role cleanup is a trivial exact
matching task once enough unique coordinates survive. Role association
superposition, noise, aliases and source qualification are separate.
No native physical language generation.

Reproduce: obtain pinned Blue source via exact public repo URL,
verify SHA; run benchmark_blue_hmt_roles --assets pinned assets --blue path.
