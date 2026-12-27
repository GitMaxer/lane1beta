# Disentangling object novelty from question novelty with exactly frozen prior skill

Source [a1666d01d7dfccb0d9ec6ebb15177b300e8a4844](https://github.com/GitMaxer/lane1beta/commit/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844), actual current main at launch. Full fresh native Flat 16×1024, CPU seeds131 and149, public BPE, five output candidates, existing consistent ordered preparation. Same original fixed train panel as [factorial role research](../factorial-roles/README.md), no private checkpoint/corpus, no source changes or CUDA claim. Crucially **no refit with new rows**: reconstruct prior LocalProjector FP64 Gram/cross/counts in exactly the original order from authentic recorded native event vectors, checking every FP32 feature SHA and prior support. Actual prior initial owner/W/non-W digest exact, reconstructed **entire fitted runtime digest exact** to the earlier run before testing. Original actual 32/32 trained answers, committed IDs, finish and physical ticks replicate exactly; not just an aggregate or a new fit. Exact rollback after each of 8 cells, frozen non-W state unchanged. Native temporary budget 1GiB, accounting valid and live0 each time. Guards both exit0, peak RSS 3312.0–3329.1 MiB.

## Crossed controlled protocol

All four scene cells (both assignments × both queries) in four conditions, exact same two scene sentences and original semantic relation, changed only object names and/or the **question** phrasing. Both assignment and referent fully balanced. Sixteen prompts per condition/seed. New object pairs (mug/pot, carpet/pillow, ape/pig, giraffe/zebra) not present in *any* of the prior train/heldout prompts; question wrappers are new relative to the original training scene in that condition, and all 48 novel complete prompts are not in the previous panel. New objects reused identically in new-object conditions to isolate question factor. Same objects reused in same-object conditions. All rows fixed before observing results. No target appended to input, no teacher observation or helper fit on new cases. Instrument the actual free distribution transparently, tracking real scores, first query/feature, event availability and Mesh winners on the owner, remove observer before evaluation exits. 128 free evaluations, real max3 tokens, recovery cap1, greedy and same W; 96 new prompts/evaluations across the two seeds (48 unique new strings shared across seeds).

| Object novelty | Question novelty | First correct | Exact content+learned EOS | Fully correct scenes | No Mesh after first selection |
|---|---|---:|---:|---:|---:|
| No | No | 32/32 | **32/32** | 8/8 | 0/32 |
| No | Yes | 14/32 | **11/32** | 0/8 | 6/32 |
| Yes | No | 16/32 | **16/32** | 0/8 | 0/32 |
| Yes | Yes | 13/32 | **12/32** | 0/8 | 3/32 |

Seed131 exact 16/16, 3/16, 8/16, 5/16 respectively; seed149 16/16, 8/16, 8/16, 7/16. All **128/128 first positions eventful**; actual native argmax matches first committed selection in 128/128. Nine later no_mesh events (all after first content committed, four after correct first token) are explicitly counted, all seed131 and all under question novelty. All other finishes learned EOS; premature EOS count 0,1,0,4 across conditions. Remaining failures are wrong initial answer, not merely failed stopping. No novel scene passes all four crossed cells; same-object rewording 1/16 assignment-pair both and 1/16 referent-pair both; new-object same-question 1/16 assignment-pair, 0/16 referent-pair; both new 0/16 either axis. These are small fixed panels, no claim of a universal larger question effect.

## Native score and feature evidence

| Condition | Median correct target margin (target − max other native logits) | Median query L2 vs matched seen cell | Median feature L2 vs matched seen cell | Median cosine of scene target contrast vs matched seen scene |
|---|---:|---:|---:|---:|
| Seen/seen | +0.2346 | 0 | 0 | 1 |
| Seen/new question | −0.1157 | .669 | 1.358 | .0344 |
| New objects/seen | −0.0034 | .897 | 1.710 | −.0211 |
| New/new | −0.0214 | 1.025 | 1.834 | −.00254 |

The actual first-position score margin falls below zero in all novel conditions on median, despite all first Mesh events available. The within-scene balanced target contrast d=(f00+f11-f01-f10)/2 remains present (median norm .2251 seen, .2208 new question, .2025 new objects, .1526 both new), but its direction relative to the matching trained scene is near orthogonal. **Identical scene facts and object names do not protect the learned role binding from even question-level paraphrase.** Changing only names also severely weakens transfer. This rules out a purely new-object explanation; it identifies native query/feature/score instability and a separate late event opportunity failure. The six EOS failures for seen object/new question occur in seed131 family B, not seed149, so do not generalize instability rates as hardware/trait facts. Geometric evidence is observational, not proof solely of a single specific module.

## Next controlled research

Do not tune on any of these 48 novel strings. Compare matched training-event budgets: identical repeated rows vs diversity of changed question phrasing vs diversity of object identities vs crossed diversity, with an entirely new third set of question wrappers and object pairs held out. Measure same native score margins, actual all-four exact+EOS, feature contrast alignment and EOS event availability. Train-only feature-level contrast alignment can be studied beside a native learned role representation if the ordinary capacity-matched fit fails; no heldout labels, hardcoded answer map, external model, or global default changes. Keep native state frozen until demonstrable transferable skill; then assess actual whole-organism online plasticity independently.

## Reproduce

Clean source checkout above and current ledger checkout with original factorial raw receipts; same public BPE assets as prior. One bounded process at a time (Linux 300s/4.35GiB).

```bash
export PYTHONPATH="/path/to/pinned/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in 131 149; do
  python ask-to-test/baseline/linux_guard.py python \
    ask-to-test/novelty-factor/native_novelty_factor.py \
    --assets /path/to/public/assets --seed "$seed" \
    --reference "ask-to-test/factorial-roles/consistent-seed${seed}.jsonl.gz" \
    > "seed${seed}.jsonl" 2> "seed${seed}.stderr"
done
```

[Independent score/geometric recomputation](analyze.py), [summary.json](summary.json), two compressed raw feature/score/free receipts, guard outputs. Five-output constrained W-only skill, not unrestricted-vocabulary or biological memory evaluation.
