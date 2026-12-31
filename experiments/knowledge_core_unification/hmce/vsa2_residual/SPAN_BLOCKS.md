# Ordered multi-BPE span structural transfer

Extension of the detached block operator. The original single-token
authored mention schema remains unchanged. This test introduces a new
explicit schema `hmce2.authored-ordered-span-slots.v1`, with strict
cross-schema refusal at acquisition, validation and read. No learned
span detection is provided. Mention spans are supplied by the authored
fixture and verified against actual tokenizer source spans.

For each mention, pool its actual BPE/VSA token vectors using
normalize(mean(v) + .25 * mean(position_weight * v)), with positions
linearly spaced from −1 to +1. The two context blocks exclude all
mention tokens. All features are source-only. Retaining order within a
span avoids a simple mean alias, but the result is not claimed to be an
injective identity representation. Opaque source identity must stay
separate. The input's true native temporal path is also executed and
logged; no physical event or learning occurs.

Two actual Flat seeds 8311/8317, full original GPT2 BPE50,257, 2×128 CPU,
Torch2.9.1/NumPy2.3.5. Opaque names use two words, hyphenated compounds
and Unicode compounds; 592 distinct full span-ID sequences per seed,
2–5 actual BPE tokens per span. Source and target texts use the same
verified mention identity spans in their changed positions. 7,160 actual
native token observations and 39,936 temporal codec events per seed,
chemistry/cortex clocks 0→0. Same source-wise fixture compared across
seeds. All group splits and held protocol as BLOCK_OPERATOR.md.

| Result | Two seeds |
|---|---:|
| Learned swap, all template contexts | 96 correct / 0 wrong / 0 refused |
| Learned voice, known vs unseen context | 48 correct / 0 wrong / 48 refused |
| Two-hop intermediate | 64/64 exact |
| Two-hop final | 32 correct / 0 wrong / 32 refused |
| Naive first/last-token swap (not whole span) | 0/96 exact |

The learned copy assignments are [1,0,2,3] and [1,0,-1,-1] for swap
and voice respectively, independently recovered in both seeds without
a supplied assignment. Success is conditional on the supplied complete
span boundaries; this is not evidence that native Flat discovers or
extracts them.

Separate source token order diagnostic: 48 reversed two-word spans per
seed with exact reversed BPE token sequences. Bag mean is bit-identical
in 96/96 reverse comparisons. Ordered pooling avoids all 96 of those
aliases, minimum component differences .0982/.1077. This does not rule
out other collisions. The diagnostic uses actual native token vectors
and no target or fact labels; it is disjoint from operator groups.

The original single-token contract tests and new cross-schema test
passed 4/4. Both actual native seeds completed. No native physical
learning, world fact retrieval, language accuracy or generation claim.
The operator can consume more complete authored role spans; the
upstream learned producer and source-qualified context remain open.

Run:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.hmce.vsa2_residual.span_block_probe --root . --assets /path/to/asset_root --seeds 8311 8317
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_residual.test_span_schema
```
