# Issue #22 — matched native vs consistent novelty factorial (direction 3)

Independent request [8133265749](https://github.com/GitMaxer/lane1beta/issues/22#issuecomment-8133265749), direction3, exact source [a1666d0](https://github.com/GitMaxer/lane1beta/commit/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844). Same seeds131/149, full 16×1024 native CPU, public BPE, five output candidates, exact original factorial owner/W fit per mode (fresh stock owner restored from real native teacher feature receipts of [previous factorial](../factorial-roles/README.md)). No new teacher capture or fit on heldout complete strings; compare 128 new native stock free generations to 128 already-verified consistent free generations from identical [novelty-factor panel](../novelty-factor/README.md).

Every scene crosses both assignments and both queried referents. Isolate seen/new objects × seen/new question phrasing. Both semantic facts unchanged in question-only, both new object groups use identical new object pairs. All input texts and targets match across modes, exact native full owner before/after each cell, non-W unchanged, genuine native first logits and event availability. No answer roles/IDs injected into context features. An output is correct only if [target,EOS] committed and learned_eos finish. Actual previous native trained baseline results exactly replicated (committed IDs/finish/ticks), not a new fit. Both new guards exit0, no source alterations.

| Object / question | Stock exact+EOS | Consistent exact+EOS | Stock/consistent full four cells | Stock/consistent signed association contrast margin median |
|---|---:|---:|---:|---:|
| Seen / seen | 16/32 | 32/32 | 0/8 / 8/8 | 0 / +.26082 |
| Seen / new | 14/32 | 11/32 | 0/8 / 0/8 | 0 / −.00195 |
| New / seen | 14/32 | 16/32 | 0/8 / 0/8 | 0 / −.00085 |
| New / new | 9/32 | 12/32 | 0/8 / 0/8 | 0 / +.00655 |

All 256 first native distributions eventful; stock four later no_mesh stops in new/new group; consistent six new-question-only and three new/new (all seed131). Premature EOS separately recorded. Median signed association contrast is the mean of four correctly oriented within-family score differences per scene (each cell target score minus other same-family target), then median across eight scenes. Stock 0 in all conditions because assignment-flip pairs are exact aliases. Actual all four positive within-family native margins: 0/8 stock everywhere, 8/8 consistent seen baseline, 0/8 consistent in each novel condition. The novel consistent average contrast is close to zero and **never all four correct**. Older feature-direction finding now backed by actual native readout association margins, not just geometric aliases.

Across each condition, stock 16/16 assignment query+feature pair aliases and 8/16 referent query+feature pair aliases; consistent zero for both factors, does not cure cross-scene binding. Seen-object/new-question stock can get more individual answers than consistent on this small panel but it is alias-bound, cannot pass the four-cell gate. Both modes fail heldout relational generalization. Native vs consistent comparison verified on current pin, no learned role representation or full-vocabulary claim.

## Reproduce

From ledger root, exact source checkout and public BPE assets:

```bash
export PYTHONPATH="/path/to/pinned/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in 131 149; do
  python ask-to-test/baseline/linux_guard.py python \
    ask-to-test/novelty-native-control/native_novelty_control.py \
    --assets /path/to/public/assets --seed "$seed" \
    --reference "ask-to-test/factorial-roles/native-seed${seed}.jsonl.gz" \
    > "seed${seed}.jsonl" 2> "seed${seed}.stderr"
done
```

[Recompute both modes](analyze.py), [summary.json](summary.json), [seed131](seed131.jsonl.gz), [seed149](seed149.jsonl.gz). Exact code SHA, 256 compared free responses (128 new +128 previously published matched control), 3304/3314MiB peak. No modifications to main. Outcome: **FAIL** novel all-four transfer, both modes; actual bounded training improvement in consistent only.
