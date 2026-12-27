# Independent native short-token and relation retention — 2026-12-27

Source pin: [fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267](https://github.com/GitMaxer/lane1beta/commit/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267). Two fresh CPU Flat owners (16×1024, seeds 43 and 97, PyTorch 2.14.1+cpu, two threads), actual public GPT-2 BPE, five output candidates: red (2266), tan (25706), cat (3797), dog (3290), EOS (50256). No master checkpoint, private corpus, external language model, production mutation, or CUDA claim. The four targets are all three-character words, intentionally challenging the fresh native CA3 length filter. Exact distinct initial runtime/initial W digests are recorded. Original prompts and committed IDs, per-teacher physical event frames, finish reasons and raw full rollback stage digests are in the compressed receipts; summary independently recomputes exact answers from committed IDs.

Protocol fixed before observation: A=red/tan; B=cat/dog; each family has eight training and six disjoint heldout prompts, with balanced two-target copy contexts and same-scene contrast queries. Words, scene order and query referents are controlled within each pair; question asks about only one of two explicitly named scene entities. Two independent initial seeds, same prompts (not independent corpora). Actual native teacher distributions capture content and EOS only on a Mesh event. Fixed-ridge .1 FP64 LocalProjector, no hidden surrogate. Evaluate actual free greedy, at most three tokens, same recovery cap 1. Exact means committed IDs [correct target, EOS] and learned_eos finish. Non-W state is frozen; per-stage complete exported runtime SHA restored, non-W SHA invariant after changing W. B-only replaces W with a fit using only B; loss of A under this control is not evidence that native online plasticity has forgotten A. Cumulative fit adds A+B Gram, cross and counts without replaying raw A at accumulation; sufficient-statistics memory only.

## Actual independent runs

| Seed | A before | A after A | A after B-only | A after cumulative | B after B-only | B after cumulative |
|---|---:|---:|---:|---:|---:|---:|
|43|0/14|8/14|0/14|8/14|8/14|7/14|
|97|0/14|8/14|0/14|8/14|8/14|8/14|
|Combined|0/28|16/28|0/28|16/28|16/28|15/28|

All **16/16 previously acquired exact A responses** (10 train + 6 heldout) retained by cumulative fit, versus 0/16 by B-only replacement. Acquisition was substantially weaker than previous seed71 four longer colors: A train 10/16, heldout 6/12. Cumulative B train 10/16, heldout 5/12. This is only 31/56 exact combined; retention of a partially acquired skill does not establish language mastery. All 64 teacher positions observed a Mesh event (32 content, 32 EOS). After cumulative fit, all 56 free attempts stop via learned EOS, zero no_mesh_event, but two premature EOS and 23 other wrong outputs; termination availability did not solve discrimination.

Critically, **0/8 heldout same-scene relational pairs both exact** after cumulative fit; 4/8 train pairs both exact. After A-only/ B-only, 0/4 heldout relation pairs both exact for respective family. Heldout paired relations have two correct of four prompts per family and seed (half the items); the pair-level metric rules out claiming relational transfer. Errors differ by seed even when aggregate A acquisition matches. Examples: seed43 train copy “The cloth is red. Name its color.” → tan; seed97 same wrapper with tan → red. Both seeds return the same answer for each of those two opposed inputs within their own seed. The two short-label train examples are a hypothesis of an upstream alias, not measured feature identity in this run.

Both bounded processes exited 0, peak RSS 3317.7/3324.1 MiB. 168 actual free evaluations (84 per seed) and 64 teacher positions. Exact rollback acceleration uses the previous ledger's private lazy/uncompressed mode, which had 52 corrected CPU contracts on cad6c5d; flat.py is unchanged between pins. Source new chemistry/synapse/integrated paths are not claimed covered exhaustively here. No runtime source changes installed. Observed results must not be extrapolated to unrestricted vocabulary, biological retention, full online learning, or context comprehension.

## Next discriminating test

Prior causal probe showed the >=4 CA3 fallback filter can exactly alias inputs containing red/cup, so compare captured decoder query and native feature bytes for the four short-label copy/relational train pairs, under stock, floor3 and existing opt-in consistent mode, matched exact anchor and event support. Also inspect whether role/filler identity survives when only the referent changes. Avoid tuning on heldout pairs; require both correct plus learned EOS on untouched scene pairs before claiming context acquisition. Only then assess actual native plasticity and compare retained baseline.

## Reproduction

Use an independent clean checkout of source SHA above, separate public GPT-2 vocabulary/merges (SHA256 documented in summary), and ledger checkout to run. Linux wrapper stops on 4.35 GiB or 300 seconds; run one process at a time. Example from ledger root:

```bash
export PYTHONPATH="/path/to/pinned/source:$PWD/ask-to-test/evaluation"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in 43 97; do
  python ask-to-test/baseline/linux_guard.py python \
    ask-to-test/retention-scale/native_short_context_retention.py \
    --assets /path/to/public/assets --seed "$seed" --mode lazy_unpacked_cpu \
    > "cpu-16x1024-seed${seed}.jsonl" 2> "cpu-16x1024-seed${seed}.stderr"
done
```

See [summary.json](summary.json), [seed43 raw](cpu-16x1024-seed43.jsonl.gz), [seed97 raw](cpu-16x1024-seed97.jsonl.gz), and the [previous baseline](../evaluation/README.md).
