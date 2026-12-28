# V621 – Staged real local content then termination

Repeat seed 6091 with the same teacher schedule as V619, but for the first three B waves admit only target content-column updates (STOP makes no projector write), then only the EOS-column update for wave four. Fixed source-column norm budget throughout. Final mixed wave admits both. All native teacher events are still physically processed, even when the projector write is gated. Full normal vocabulary generation, no routing or forced finish.

V619 and V621 have equal pre-B and post-B W hashes, A and B pre-generation results, source-memory content digest and archived A matrix bytes. The entire native owner anchor hashes differ (source version receipts also differ) across the two executions; therefore this is a same-seed repeated control, not a byte-identical across-run A/B. Exact rollback within V621 is verified.

| Stage | A /12 | B /18 | U /12 | Cumulative replay ticks | Scored token credit | Local changed-column slots |
|---|---:|---:|---:|---:|---:|---:|
| B1 | 12 | 0 | 0 | 66 | 12 | 7 |
| B4 | 12 | 4 | 0 | 234 | 50 | 27 |
| mixed | 9 | 1 | 8 | 542 | 136 | 99 |

Staging protects A early, but teaches fewer B at B4 than split V619 (4/18 vs 10/18); U refusal after mixed improves from 5/12 to 8/12 while A improves from 8/12 to 9/12, yet B falls to 1/18 in both. This is not sufficient for promotion. At B4 four B and all wrong U must not be interpreted as refusal: four B immediately emit EOS, ten B are nonempty wrong, all U nonempty wrong. After mixed each of the 17 incorrect B and four incorrect U is nonempty wrong. The raw per-family and per-case rollout results are in JSON.

50,238 unsupported columns exactly unchanged, source inventory/payload unchanged. Pre-acquisition feature archive (26 × 516) verified against receipt and source pins. No change to production source or default policy.
