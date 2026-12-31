# Y229 — ordered low-rank recurrence, long-chain reality check

**Detached candidate.** Actual learned Wave15A residual `Memory` (frozen Θ, independently observed mutable R), not hand-coded target operator. Three fresh seeds 10139/10141/10151 × 256/512D × clean rotations/noisy nonorthogonal maps, 60 panels, 1,440 held paths, lengths 1/2/8/32/64. Sequential and compiled-prefix recurrence compared every actual intermediate vector, status, source/Theta pin and cue origin against original `Memory.compose`; maximum absolute difference 4.91e-15, no status/pin discrepancies. 3/3 tests include source revision (old relevant path stale; unchanged B remains bitwise equal), unknown context, high norm, and exact support boundary fallback. No native/factual authority.

| Noise | Length | Independent truth correct / wrong / refused (144 each) | Warm prefix vs stock FINAL-ONLY time ratio |
|---|---:|---|---:|
|0|1|144/0/0|0.28×|
|0|2|144/0/0|0.40×|
|0|8|144/0/0|2.07×|
|0|32|144/0/0|6.88×|
|0|64|144/0/0|11.99×|
|0.01|1|120/24/0|0.27×|
|0.01|2|120/24/0|0.54×|
|0.01|8|65/18/61|1.91×|
|0.01|32|2/2/140|2.60×|
|0.01|64|0/0/144|2.07×|

Correctness criterion relative squared error <1e-6 (clean), <1e-3 (noisy), independently generated clean true responses; original stock and both recurrence methods have the same results. **68 accepted noisy paths are wrong by the strict threshold; 345 refused total.** Faster recurrence does not improve semantic acquisition; current per-hop support gates do not establish end-to-end accuracy. Do not extrapolate long clean synthetic rotations to real language. For short paths, use stock; vectorized prefix is useful only for recurring longer paths with stable M. Compile cost recorded, numeric prefix/Gram/guard storage 67,088 bytes at 64 steps/rank8 (excludes metadata; not backing M). Timed warm against stock final-only that discards intermediate vectors, not only original full trace. No fallbacks on benchmark interior; exact boundary tests intentionally fall back. [Raw panels](results.json), [derivation](PLAN.md).
