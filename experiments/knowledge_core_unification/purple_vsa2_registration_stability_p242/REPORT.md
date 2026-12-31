# P242 — Separate registration-only normalization drift from semantic accuracy

Two fresh real native Flat2x128 owners with genuine local SLL learning, 512 physical ticks total and 48 actual local W updates. Incremental small registered vocabulary (7 old IDs), then no-learning registration of 32/256/4096 legal original BPE IDs from exact matched checkpoints. Existing external authorized transactional native_slot_bundle.extend_native_vocabulary explicitly preserves old W, strong comparator. Inline append-only candidate normalizes only new columns. Source feature, actual final-source frame bytes and clocks identical.

| Seed | Native max old W difference | Native max old raw logit drift | Guarded / inline drift | Native old rank1 before→after |
|---:|---:|---:|---:|---:|
| 11693 | 0.159030512 | 1.10895538 | 0 / 0 | 3/4 → 4/4 |
| 11703 | 0.140721962 | 1.10305023 | 0 / 0 | 3/4 → 4/4 |

All three added sizes yield identical numerical old-column change per seed, zero old bytes/logit drift in guarded and inline, exact new-column parity in all six matched comparisons. Same actual inputs/source frames, no physical ticks **during registration**; evaluation ticks have exact restoration. Native change is analytically accounted by old column renormalization. **Important counterevidence:** in both owners the unguarded renormalization improved restricted old target rank1 from 3/4 to 4/4, also in full current registered candidate set. Therefore do not claim empirical semantic degradation from this operation in this corpus. It violates stationarity of already learned scores, not necessarily accuracy; intentional normalization can be a separate controlled learning operation. Existing guarded wrapper already fixes byte invariance. Inline candidate may reduce extra copy but not timed and no new semantics.

P243 independently demonstrated guarded wrapper still resets RMS history on next actual update. P244 checks longer-term semantic effect of preserving RMS. Ordinary full original vocab training pre-registers all50,257 IDs; this diagnostic concerns incremental entrypoints. Neither P242 nor P243 is a general acquisition proof. Unit1 pass. No active runtime patch/default.
