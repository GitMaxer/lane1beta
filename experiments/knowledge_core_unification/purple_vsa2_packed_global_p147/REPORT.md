# P147 — Bit-packed exact global codebook: qualified prototype

576 actual independently captured active/passive input sources resolve to 144 keys per seed. Two new native BPE seeds, D=256/512, same sealed page layout. 82,944 exact full-vocabulary integer score comparisons, including refusal parity with independent scalar Stable.read. No answer/fact cache. Revision, conflict and stale pin controls passed.

| Seed | D | Dense bytes | Packed bytes | Stock (s) | Dense (s) | Packed (s) | Stock/packed |
|---|---:|---:|---:|---:|---:|---:|---:|
|10579|256|99840|6240|0.7217|0.0140|0.0130|55.4×|
|10579|512|199680|12480|0.7127|0.0211|0.0211|33.8×|
|10583|256|99840|6240|0.5700|0.0105|0.0105|54.3×|
|10583|512|199680|12480|0.6597|0.0141|0.0169|39.0×|

All four preregistered gates passed. Packed code bytes are 1/16 of precomputed int16 representation; matrix decode allocates transient dense scratch, and page M/directory/evidence are unchanged. Strong dense comparison is near parity (one D512 panel packed slightly slower). The 33–55× gain versus scalar reconstruction is principally deterministic code reuse and batched exact arithmetic, not compression by itself. Cold compile ~5–9 ms. No physical ticks, no default integration.
