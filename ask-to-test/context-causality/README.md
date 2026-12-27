# Causal localization: short BPE identity erased before native SLL

Source [fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267](https://github.com/GitMaxer/lane1beta/commit/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267), two independent CPU seeds 43/97, fresh full 16×1024 native Flat, real GPT-2 BPE, five output candidates red/tan/cat/dog/EOS. Exact initial exported state and W match both previous [short-token retention panels](../retention-scale/README.md). Same previously fixed train/heldout prompts and event-driven native generation, no private checkpoint/corpus, no source changes or GPU claim. Raw diagnostic records all sensory calls, selected CA3 pole, prepare and decoder query, actual presented input, first native SLL feature vector, event and raster/Mesh hashes. One exact restored owner per seed, W unchanged. 128 real first-position observations, all 128 eventful, four matched arms ×16 train-only prompts ×2 seeds. All six bounded CPU jobs exit 0.

## Cause directly verified

- [flat.py:5522–5527](https://github.com/GitMaxer/lane1beta/blob/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267/ziwago/organism/flat.py#L5522-L5527): when no CA3 pole is admitted, the fallback content IDs exclude every decoded BPE piece shorter than four characters. The preceding clause-content predicate accepts at least three ([5350–5357](https://github.com/GitMaxer/lane1beta/blob/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267/ziwago/organism/flat.py#L5350-L5357)). Fresh owner: one fallback pole, no recalled pole indices, empty learned role bindings throughout.
- Opposite target prompts have distinct raw stimulus vectors in **16/16 paired observations**. In stock, identical fallback IDs in 12/16 pairs cause bit-exact equality of the CA3 pole, decoder query and SLL features; all pairs eventful. Eight copy pairs lose the actual three-character label; four relation pairs lose the three-character referent. E.g. “The cup is red. The hat is tan. What color is the cup?” vs hat both pass only the token “ color” at fallback. This loss happens before the Mesh decoder; more training of that exact deterministic feature cannot resolve opposite labels. Longer coat/scarf and bear/wolf query pairs remain distinguishable.
- Disposable floor3 changes only that fallback predicate, keeping stopword policy. All 12 aliases disappear, with exact same underlying owner. Existing opt-in consistent ordered residual ([flat.py:2473–2532](https://github.com/GitMaxer/lane1beta/blob/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267/ziwago/organism/flat.py#L2473-L2532)) leaves 12 fallback/pole aliases but distinguishes every final query and feature. Combining floor3+consistent distinct too; combined arm is **diagnostic only**, no learned-quality test.
- On the 12 previously colliding pairs, median Δ query/feature L2 = floor3 .063/.130, consistent .297/.707, combined .295/.711. Exact feature-only deterministic ceiling rises from **20/32 to 32/32** for every intervention on these train examples. This is a ceiling, not a heldout result. A second source gate [flat.py:2220–2225](https://github.com/GitMaxer/lane1beta/blob/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267/ziwago/organism/flat.py#L2220-L2225) still gives shorter pieces .25 vs 3.5+ ACh weight, a plausible reason for small floor3 feature separation; not separately causally tested here.

## Does this improve actual free language?

Four new fits (floor3/consistent × two seeds), exact previous full initial digest, same A capture → A-only W install → B capture → cumulative FP64 Gram/cross/counts W install. Intermediate A/B-only evaluation panels omitted because previous evidence verified exact rollback; no change to teaching sequence. Each arm uses the identical intervention for native teacher and native free generation. Fixed ridge .1, no heldout tuning, same cap one additional recovery window, greedy at most 3 tokens, only W changes and full non-W digest invariant after each capture/fit/panel. 112 new real free generation attempts, 128 teacher token positions (127 eventful), stock 56 free attempts from the preceding study, exact committed IDs and learned EOS recomputed by analyze.py.

| Method | Train exact+EOS | Heldout exact+EOS | Heldout copy | Heldout relation items | Heldout relation pairs both exact | Learned EOS |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 20/32 | 11/24 | 3/8 | 8/16 | 0/8 | 56/56 |
| Floor3 | **32/32** | 9/24 | 2/8 | 7/16 | 0/8 | 56/56 |
| Consistent | 31/32 | 13/24 | 5/8 | 8/16 | 1/8 | 54/56 |

Floor3 classified all 32 training inputs correctly, exactly reaching the lifted ceiling, with **12 gains, zero losses**, but heldout 3 gains / 5 losses. Thus removing an exact alias is sufficient for training memorization, not context transfer. Consistent train 12 gains/1 loss, heldout 6 gains/4 losses, net +2. It also incurs two no_mesh_event stops on seed97; A-train-2-tan lost native EOS event in teaching and later after committing tan in free generation, A-heldout-1-tan no event before first selection. No silent rejection of these failures. In both seeds the stock/ floor3/consistent heldout relational item score remains near half and just one consistent scene pair is fully correct. No default change. The study distinguishes lexical addressability, learned separability and withheld relational generalization; only the first two are robustly improved.

## Recommended next experiment

Use the verified train-only contrast aliases as a unit gate; avoid optimizing heldout scenes. Test a matched native short-token ACh weighting intervention (separately from fallback), before considering any broad gate harmonization or reindexing. Then establish role-to-referent acquisition via balanced *swapped scene assignments* (same object and query, opposite answer) crossed with swapped query referents; reserve new objects/relations for unseen panels. Native learned role dictionary is empty in this fresh owner and must not be replaced with benchmark-specific regex or external answer lookup. Compare exact feature separation, actual balanced pair accuracy, event support before EOS, and only then actual physiology plasticity. No evidence that this fresh-owner filter outcome applies to an existing trained CA3 bank without an independent matched check.

## Reproduce

From ledger root, one bounded Linux process at a time; separately check out the pinned source; use the public BPE assets from prior report. Set two CPU threads. CPU diagnostic rollback uses the prior disposable lazy/unpacked implementation (52 earlier selected CPU contracts; flat.py unchanged at this pin). No private data.

```bash
export PYTHONPATH="/path/to/pinned/source:$PWD/ask-to-test/evaluation"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in 43 97; do
  ref="ask-to-test/retention-scale/cpu-16x1024-seed${seed}.jsonl.gz"
  python ask-to-test/baseline/linux_guard.py python \
    ask-to-test/context-causality/native_short_context_causal.py \
    --assets /path/to/public/assets --panel-receipt "$ref" --seed "$seed" \
    > "diag-seed${seed}.jsonl" 2> "diag-seed${seed}.stderr"
  for mode in floor3 consistent; do
    python ask-to-test/baseline/linux_guard.py python \
      ask-to-test/context-causality/native_short_context_fit.py \
      --assets /path/to/public/assets --reference "$ref" --seed "$seed" \
      --intervention "$mode" > "fit-${mode}-seed${seed}.jsonl" \
      2> "fit-${mode}-seed${seed}.stderr"
  done
done
```

[Independent recomputation](analyze.py), [summary.json](summary.json), six compressed raw receipts and guard outputs. Peak 2489–2492 MiB diagnostics, 3302–3315 MiB fits. No training on heldout or use of target text for assigning role mappings. This is not generalized language, unrestricted vocabulary, or biological retention.
