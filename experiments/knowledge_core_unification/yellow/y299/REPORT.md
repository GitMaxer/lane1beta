# Y299 — lossless adaptive precision for physical signed-event memory

Actual archived antipodal event pairs have a much stronger exact numerical property than expected: subtracting the two native FP32 raw populations and dividing by two in FP64 is exactly representable in FP32 on **every** observed raw odd coordinate across five independent captures. Projected odd coordinates are almost all representable, but not universally. A blanket FP32 conversion would silently alter 491 projected values.

Choose the smallest of four strong compressed FP64 layouts (plain/byte-plane and temporal XOR versions), exact FP32 plain/byte-plane, or FP32 base plus exact sparse FP64 exceptions, all with identical explicit owner/encoder/source pins, event ticks, sign-pair digests, dense and envelope digests. Decode validates exception mask, bounded size, finite values and original FP64 bits. Negative zero and FP32 overflow/underflow cases tested. This is a detached storage codec, not source authentication, a future-state prediction, or native learning. Source authority remains the caller's HKB gate.

Five existing Y272/Y280 owner captures, 8,512 previously recorded true ticks, 380 signed pairs per lane:

| Lane | Exact original FP64 coordinate count | FP32 roundtrip exact | Complete adaptive bytes | Strong raw64-only baseline |
|---|---:|---:|---:|---:|
| Raw 128 | 184,832 | 184,832 / 184,832 | 628,130 | 664,812 |
| Native projected 256 | 369,664 | 369,173 / 369,664 | 1,459,579 | 1,473,914 |

554,496 FP64 coordinates are reconstructed bitwise (including 491 nonrepresentable FP32 exceptions); 760 stale-owner/source and 760 corrupt records refused. The raw logical numeric payload is exactly halved, but complete compressed archive gain is only **5.52% raw / .97% projected, 2.39% combined** against the strongest tested adaptive FP64 archive. On projected lane choose exact FP32 177 records, mixed precision 33, original 64-bit 170. The codec chooses bytes, not a held answer, and never drops precision to get a smaller number. Keep optional if bitwise storage is needed.

An explicit negative alternative: use Y297 actual low-rank learned chart as an integer-quantized predictable state, store coefficients plus exact XOR residual (all reconstructed bitwise). For the two Y280 owners' 77,824 previously observed target raw coordinates, coefficient+XOR payload alone 282,922 B vs 137,882 B exact32 compressed (before 4,096 B chart basis overhead); fails to improve storage despite low-rank geometry. Predictive chart structure is not guaranteed to compress floating-point residual bits. Use exact precision detection rather than force low-rank compression into all physical data. No claim beyond these exact captured values, no new ticks.
[Implementation](codec.py) · [Measured receipts](results.json).
