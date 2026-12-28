# EOS strength versus direction: a causal decomposition, not a norm-clipping fix

Follow-on to [single-column causality](EOS-CAUSAL.md). Same tiny original lexical panel, CPU native Flat 4×256, pinned source `a1666d0`, all 50,257 GPT-2 tokens. Independently recreate A source-sphere fit and actual B-only native wave. On the *same actual post-B owner and all other post-B readout columns*, manipulate only EOS:

1. New EOS orientation scaled to the old norm.
2. Old EOS orientation scaled to the new norm.

No forced EOS, no logits mask, no intervention on non-W state. Actual free generation with a three-token budget counts `exact` only for complete target then spontaneously selected EOS; repeating the correct label is failure. Verify first-event feature hash matches original post-B, retain raw decisions and check final actual post-B owner restored exactly. Geometry interventions are diagnostic; this is not a native training remedy.

Seed71 EOS norm grows approximately 1→1.776 with direction cosine .904. Restoring norm but keeping post-B direction yields all six initial A target tokens, yet all six repeat the same token until budget; none emits EOS correctly. Conversely, restoring old direction at enlarged norm yields immediate EOS for all 12 A/B. The previously measured restoration of old direction *and* old norm gives 6/6 exact A on the same numeric learned owner. This discriminates overdominant magnitude at onset from orientation-related termination miscalibration. Merely normalizing EOS is not enough to recover learned target→EOS sequences.

Run `native_full_vocab_eos_geometry.py` with the same arguments as the prior causal intervention (replace filename); recompute using `analyze_eos_geometry.py`. Evidence: `eos-geometry-seed*.jsonl.gz`, `eos-geometry-summary.json`; first feature SHA, complete raw decisions, physical ticks and rollback in raw.

## Next prospective native training study

Compare existing `projector_optimizer="sgd"` versus existing `"rmsprop"` ([configuration](https://github.com/GitMaxer/lane1beta/blob/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844/ziwago/cortex/spiking_language.py#L203-L216), [actual update](https://github.com/GitMaxer/lane1beta/blob/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844/ziwago/cortex/spiking_language.py#L978-L991)) from common acquired A owner. Predeclare seeds and scale, same native B pairs/order, full vocabulary at all points, count actual eventful update receipts and physical time, record per-update EOS and each content norm/direction, two positions' target/EOS margins, first token, spontaneous proper termination, repetition/budget/eventless failures. Match pre-training state and report when physiology diverges from distinct changes to credit. A positive control must recover acquired A **and** learn B, including heldout B; neither old-weight restoration nor a decrease in empty output alone is enough. Select any further gain or regularizer by train-only criterion, preserve heldout data. No default promotion or blanket EOS suppression based on existing tiny panel.

Seed101 independently repeats the magnitude effect with direction cosine .915 and native EOS norm 1→1.817. Restoring only the old norm gives all six A first-target choices back; four complete correctly, two repeat to budget. Thus old norm plus new direction has variable and incomplete rescue across seeds, versus complete rescue by old norm and old direction (12/12 A). New direction is not an innocuous change even when column length is recovered.

| Condition (all other readout columns post-B) | A first correct | A exact+EOS | A repeats to budget | All A+B immediate EOS | B exact+EOS |
|---|---:|---:|---:|---:|---:|
| Native new EOS | 0/12 | 0/12 | 0/12 | 24/24 | 0/12 |
| New direction / old norm | 12/12 | 4/12 | 8/12 | 11/24 | 0/12 |
| Old direction / new norm | 0/12 | 0/12 | 0/12 | 24/24 | 0/12 |
| Old direction / old norm (earlier single-column swap) | 12/12 | 12/12 | 0/12 | 0/24 | 0/12 |

Both geometry runs exit0 (peak 955.4/918.9MiB), exact first-feature hash matches 48/48 in the two intervention arms, numerical post-B weight digests reproduce the earlier runs, final full post-B state restored each time. Cross-run whole/non-W state digests are not equal as noted in the causal report; interventions are exact within each run. Magnitude is sufficient to recreate early EOS with the old orientation; restoring magnitude to its prior value resolves first A selection but leaves direction-induced termination failure in 8/12. Both dimensions therefore matter to free-response success. No general language claim.
