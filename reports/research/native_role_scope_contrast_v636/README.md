# V636 preregistered: actual BPE/VSA scope contrasts, observed delimiters

**Pending input audit; no native learning or output result.** Motivation: V633 fixed-W role gains but V634 broader lexical cover adversarial false positives. Companion experiment's pinned [stream report](https://github.com/GitMaxer/lane1beta/blob/2b3864f6c5345a30f0cfc9c314da5e4a847b67d9/reports/research/operator_stream/README.md) independently shows 96/96 original links, 67/96 jitter ±3, and 4/96 correct original links among 50 accepted full-shuffle; sign correctness does not establish source lineage. Do not mix branches/merge code. This phase addresses query scope only, not automatic episode boundaries on continuous audio or reconstruction of hidden history.

A-only clause calibration adds four source forms ending in observed separators. A learned input-context marker guards each scope. Compare prior global guarded locator, expanded global guard (same additional A input forms), and observed-boundary scoped guard. Native BPE/VSA vectors, not a bag-of-words speech model; no answer token or source B label in fit. Segments carry actual delimiter fingerprint at end; one eligible role gives position, multiple eligible or internal ambiguity declines. No claim of semantic negation/refusal. Paired role assignments swap clause relation/number with actual BPE token multiset equality checked and measured; joint both-correct is stricter than pooled accuracy. Development syntax composites may reuse A-only clause components; fresh numeric fillers and novel combinations are audited. Adversarial no-query relation marker, two explicit role queries, and two counterbalanced latent histories with identical visible text, no oracle label input. For the latter, no unique observed pairing is inferable; report decline, not lucky hidden history. Primary methodology: [Gardner et al., Contrast Sets, Findings EMNLP 2020](https://aclanthology.org/2020.findings-emnlp.117/), small meaningful input changes and local decision boundaries; [Kim & Linzen, COGS, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.731/), held-out structural combinations. These motivate controls, not evidence of Lane1 quality.

### Related future episodic boundary control (not implemented here)
If the same visible transcript is compatible with two counterbalanced latent source pairings, any deterministic input-only learner receives the same input in both. Under equiprobable histories a forced unique guess has at most 1/2 latent-pair accuracy. Its sign can be correct even on a wrong source link. Use observable recurring scene cues in the identifiable condition, cue-swap sham, causal order and fixed write budget, and a separate cue-free identical-input counterbalance with required unresolved/no-write outcome. Compare window-only, causal cue-aware locality and explicitly labelled oracle upper bound; do not treat hidden scene identity as input. Test source identity/wrong-sign counts and native content+EOS separately. This proposal is not an implemented automatic boundary detector and does not change the companion branch.

## Actual input-only BPE/VSA scope audit (seeds6307 and6309)

Both independent audits have identical per-seed totals (exact input token multiset verified for all 18 pairs per seed, no substitutions by expected words).

| Per seed | Prior global | Expanded global | Observed scoped |
|---|---:|---:|---:|
| Positive correct positions /36 | 24 | 12 | 36 |
| Both correct same-bag pairs /18 | 6 | 6 | 18 |
| One correct same-bag pairs /18 | 12 | 0 | 0 |
| Negative correct declines /24 | 12 | 24 | 18 |
| False nonempty localization on negative /24 | 12 | 0 | 6 |
| Two explicit requests declined /6 | 0 | 6 | 6 |
| Identical visible cue-free histories declined /12 | 12 | 12 | 12 |

Observable clause scope isolates the intended role when the same actual BPE bag admits opposite requested numbers. Global expanded direct anchors often decline both candidates, while prior global may choose the wrong clause. Scoped resolver **still falsely localizes all six per seed "ignore the chemical symbol; report mass" negative prompts**; it is not a negation parser or permission to expose native answers. Counterbalanced cue-free examples: each identical visible input twice with opposite latent fillers, exactly identical model localization and all declined; this is only input ambiguity handling, not a native learned refusal or restored historical links. Three synthetic tests passed; raw actual input audit JSON. Next most promising: controlled scope-intent contrast to reduce false accepts, then actual native fixed-W causal scope crossover with negative questions and both-correct native content+EOS. No separate companion branch change.
