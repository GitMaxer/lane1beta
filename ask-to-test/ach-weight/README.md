# Causal interaction: CA3 filter × short-BPE sensory weight

Pinned source [fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267](https://github.com/GitMaxer/lane1beta/commit/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267) retained deliberately for matched comparison; main advanced independently with other runtime changes. Actual fresh 16×1024 native Flat, CPU seeds43 and97, real GPT-2 BPE, five output candidates red/tan/cat/dog/EOS. Exact previous initial full owner, non-W and W hashes, original previously fixed training/heldout prompts and matched A→B cumulative LocalProjector fit. No private corpus/master checkpoint, GPU claim, or production mutation. Comparison to [previous causal results](../context-causality/README.md) includes actual stock, floor3 and existing opt-in consistent arms on this exact source and seeds. Four new bounded processes, all exit0, peak RSS 3302–3320 MiB.

## Intervention

The source [compute_stimulus_vec64](https://github.com/GitMaxer/lane1beta/blob/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267/ziwago/organism/flat.py#L2218-L2225) assigns a **heuristic sensory token weight** named ach_w: non-stopword decoded BPE pieces of length >=4 get 3.5 × (1+0.15 position/length), all others .25. This is not a physiological ACh concentration manipulation. Temporarily alter exactly the length predicate >=4 to >=3, preserving weighting function and its stoplist. Independently switch CA3 fallback length >=4→>=3 ([flat.py:5522–5527](https://github.com/GitMaxer/lane1beta/blob/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267/ziwago/organism/flat.py#L5522-L5527)). Methods compiled under temporary unique names in original module globals and bound only during each evaluation, removed before exact rollback. No installed patch. Four factorial cells: stock and floor3 earlier matched evidence, ach3 and floor3_ach3 new. Consistent earlier independent comparator.

Identical A capture → A W commit → B capture → cumulative FP64 Gram/cross/counts W install, actual teacher content/EOS with native Mesh event gate, same ridge .1, recovery cap1, greedy max3. Only W fitted. All new 128/128 teacher positions eventful, 112 actual free generations. First-position query/pole/raw/presented/features recorded while performing teaching, compared with prior untrained diagnostic first-position features; B capture occurs after A W installation, so explicitly verify rather than assume that prior first-feature parity holds where relevant. Frozen non-W runtime invariant and full state restored each capture/panel.

## Results: stronger signal is not stronger context

| Mode | Train exact+EOS | Heldout exact+EOS | Heldout relation pairs both exact | Learned EOS / total | Premature EOS |
|---|---:|---:|---:|---:|---:|
| Stock | 20/32 | 11/24 | 0/8 | 56/56 | 2 |
| ACh weight >=3 only | 20/32 | 11/24 | 0/8 | 56/56 | 2 |
| CA3 floor3 only | 32/32 | 9/24 | 0/8 | 56/56 | 3 |
| CA3 floor3 + ACh weight >=3 | 32/32 | **7/24** | 1/8 | 56/56 | 8 |
| Existing consistent comparator | 31/32 | 13/24 | 1/8 | 54/56 | 1 |

**ACh weighting alone is exactly masked by CA3:** all 32/32 raw prompt vectors differ from stock, while native CA3 pole, decoder query, presented vector and first-position feature are byte-identical in 32/32, 12/16 opposed training pairs still exact aliases. All 56/56 actual committed-ID sequences **and finish reasons** are identical to the stock matched control. This is expected because the final fresh-owner fallback still selects only >=4-character pieces, not because the modified weight code was unexecuted.

When corrected fallback allows short pieces through, ACh weighting becomes causally effective: compared with floor3 alone, all 32 raw/pole/query/presented/feature tensors differ, 0/16 remaining exact feature aliases. On the 12 formerly colliding pairs, median query L2 increases .063→.513 (**8.14×**), median native feature L2 .130→1.179 (**9.07×**). For comparison, existing consistent was .297/.707. Nevertheless, all training exact (32/32) remains unchanged, heldout expected content+EOS worsens 9/24→7/24 (4 gains, 6 losses vs floor3); premature EOS increases 3→8, all eventful, no no_mesh_event. Heldout relation item score falls 7/16→5/16; one full pair passes vs zero, no robust relational generalization. Neither intervention alone nor together supports default activation; larger pair distances do not establish compositional role binding or readout generalization. Prior consistent comparator is modestly better overall, not a general solution. All denominators recomputed from actual committed IDs, no post-hoc heldout fit.

## Next discriminating protocol (not yet run)

Do not further tune lengths or ACh heuristic on this heldout panel. On a new independently seeded, balanced factorial panel, train each scene as both assignment A/B and B/A and ask about each of the two referents in each assignment, making four rows with the same two target words. For each family, reserve entire unseen object pairs and dialogue wrappers, not just individual questions. Compare stock to existing consistent preparation and a train-only intervention, require both opposing queries and both swapped assignments (all 4) correct + actual EOS. Report native query and feature aliases per crossed factor, label leakage, actual event/no-event and EOS, and compare to answer-only and referent-only baselines. This cannot be solved solely by a shortcut that always maps a queried object to its prior color/species. If the W-only fit still fails on unseen crossed scenes, assess an actually learned native role/filler/relational representation rather than an externally hardcoded role mapper. Separately explore true full-vocabulary norm-constrained fit only on a demonstrated acquisitive baseline.

## Reproduction

Use an independent source checkout pinned to fe508f8 and public GPT-2 assets of prior study. From ledger root, one bounded Linux process at a time (300s/4.35GiB guard), private lazy-unpacked rollback with prior 52 CPU contracts:

```bash
export PYTHONPATH="/path/to/pinned/source:$PWD/ask-to-test/evaluation"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for mode in ach3 floor3_ach3; do
  for seed in 43 97; do
    python ask-to-test/baseline/linux_guard.py python \
      ask-to-test/ach-weight/native_short_ach_weight.py \
      --assets /path/to/public/assets --seed "$seed" --intervention "$mode" \
      --reference "ask-to-test/retention-scale/cpu-16x1024-seed${seed}.jsonl.gz" \
      > "fit-${mode}-seed${seed}.jsonl" 2> "fit-${mode}-seed${seed}.stderr"
  done
done
```

[Recomputation](analyze.py), [summary.json](summary.json), four compressed full receipts and physical guards. No source modification, unrestricted-vocabulary or whole-organism learning claims.
