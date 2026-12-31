# P243 — Preserve the learned optimizer state on incremental vocabulary growth

**Actual native local receiver gate PASS.** Fresh owners11717/11719, 304 genuine physical ticks, 60 eventful local old-training updates. Both arms use existing authorized transactional native_slot_bundle.extend_native_vocabulary, so old W, initial new W, vocabulary and physical clock are identical. However, the existing wrapper leaves the EMA with the old shape, and the next native learn zeroes all per-column RMSprop histories. Candidate restores only the validated prior prefix and initializes exactly new entries to zero. No native runtime change.

| Seed | Added IDs | Native guarded old W delta L2 | Retained EMA old W delta L2 | Reduction |
|---:|---:|---:|---:|---:|
| 11717 | 32 | 0.0950774774 | 0.00094570528 | 100.54× |
| 11717 | 256 | 0.624639094 | 0.00625793403 | 99.82× |
| 11717 | 4096 | 7.51647091 | 0.0978533924 | 76.81× |
| 11719 | 32 | 0.0587370768 | 0.000595500635 | 98.63× |
| 11719 | 256 | 0.333267659 | 0.00333214225 | 100.02× |
| 11719 | 4096 | 4.39178228 | 0.0507073514 | 86.61× |

All six matched first actual updates: exact pre-update W, physical final-source frames, feature, full installed logits/error, new EMA and new-column applied-delta hashes. Native calculated EMA exact against actual post-update state for both arms. Old deltas fall 76.81–100.54× without touching new column updates. Prior EMA must belong to the same token prefix, finite nonnegative FP32 same device; no silent reordering. Unit1 passes including malformed prior refusal.

Limit: deliberately small registered-vocabulary diagnostic, RMSprop only. Ordinary train_examples preallocates all original 50,257 tokens, so this is not a universal/default training failure. Does not prove semantic improvement or acquisition; P244 tests longitudinal source-to-native readout in the incremental entrypoint. This is a distinction between unrelated accidental reset and deliberate controlled plasticity reset. Existing W correction is already implemented in guarded wrapper; P243 is the independent history fix.

References: [RMSprop state and equation, PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.optim.RMSprop.html); [Benzing 2022, importance-based regularization](https://proceedings.mlr.press/v151/benzing22a.html), separate model class; [Dohare et al., maintaining plasticity](https://arxiv.org/abs/2306.13812), deliberate low-utility resets, not accidental owner-wide optimizer reset; [Chen et al. 2025, pathway protection](https://proceedings.mlr.press/v267/chen25bt.html), motivation for later occupancy tests rather than proof of this runtime.
