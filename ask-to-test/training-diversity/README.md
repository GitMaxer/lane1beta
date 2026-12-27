# Matched genuine event budget: repetition versus training diversity

Source [a1666d0](https://github.com/GitMaxer/lane1beta/commit/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844), actual fresh 16×1024 native Flat, CPU PyTorch2.14.1+cpu, new independent seeds173/191, existing consistent ordered preparation, real GPT-2 BPE, five output candidates. Entirely fixed new original two-family panel; 64 training inputs (4 scene templates × 2 object pairs × 2 query phrasings × 2 assignments × 2 referents), 16 fully reserved test strings with third object pair and third question form in each template, no target leakage beyond the given scene or hand-coded answers. Eight original training anchor prompts additionally tested (short scene per family). Third objects and question forms never enter training; no test-tuned intervention.

One actual native capture pass per seed for all 64 training prompts, content & EOS at real native forward events, exact full owner restored after each cell. 123/128 and125/128 teacher positions eventful. Reconstruct the genuine FP32 feature vectors and verify every SHA on a fresh exactly identical initial owner; use actual LocalProjector FP64 Gram/cross/counts, ridge=.1, same initial W, freeze every non-W state. No synthetic features or physiology training. Each arm nominally gets 64 rows: repeat 16 base rows×4, question 32 rows×2, object 32 rows×2, crossed all64×1. Repeated rows mean reweighting exact same captured event, **not additional independent physical experiences**. Match observed event credits per family, position, target, and at EOS preceding actual target identity (finer matching added before fit after observing missing EOS, never using test scores). Use min available count across arms, deterministic seeded SHA ordering of rows/repetition, no dependence on predictions. Match 116 real feature credits per arm seed173 and122 seed191; same exact per-slot quota in all four fits. Distinguish zero/missing events, never fabricate credit. Test 24 exact native greedy free generations per arm with same native budget, cap one recovery. Entire fitted state and non-W digests restored; 192 real free evaluations, four guard exits0. No production/source changes.

| Arm | Unique native training rows | Heldout exact+EOS seed173 / seed191 | Combined | Fully correct new scenes | Median first target margin |
|---|---:|---:|---:|---:|---:|
| Repeat | 16 | 4/16,5/16 | 9/32 | 0/8 | −.3526 |
| Question diversity | 32 | 7/16,3/16 | 10/32 | 0/8 | −.1587 |
| Object diversity | 32 | 6/16,6/16 | **12/32** | 0/8 | −.0954 |
| Crossed diversity | 64 | 5/16,6/16 | 11/32 | 0/8 | **−.0416** |

Question 6 gains/5 losses, object 6 gains/3 losses, crossed 5 gains/3 losses vs repetition on the same heldout prompts. Object diversity improves response count in both new seeds (+2,+1), question variation improves one and worsens the other (+3,−2), crossed raises median actual native target margin but still below zero, +1 response per seed. **No heldout full four-cell scene success.** All variants show nearly same original anchor exact+EOS (repeat/question/object 13/16, crossed12/16); first content correct16/16 for first three, crossed15/16, original anchor no_mesh3/16 per arm. Every arm heldout first event support31/32, same one native no_mesh, learned EOS31/32; premature EOS1/3/2/2. Therefore score changes mostly not explained by missing event count. More diversity helps some responses and margin but not robust role association. This is a bounded paired small-panel result, not a basis to claim full language ability or select an optimum.

## Scientific follow-up

Train-only alignment of the balanced target-association contrast across independent scenes may improve transferable geometry, but any comparison should preserve actual native events, use matched credit and independently reserved scenes, and test actual generated all-four success. A static W objective cannot itself change non-W physiological representations. If no strong transfer after matched diversity, assess native learned role memory/physiology separately rather than continue adjusting question heuristics on the heldout rows.

## Reproduce

From ledger root, exact source checkout and public BPE assets. One CPU process at a time; per-process guard RSS4.35GiB/300s. Captures/fit split so independent stages each guarded.

```bash
export PYTHONPATH="/path/to/pinned/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in 173 191; do
  python ask-to-test/baseline/linux_guard.py python \
    ask-to-test/training-diversity/native_matched_diversity.py \
    --assets /path/to/public/assets --seed "$seed" --stage capture > "capture-${seed}.jsonl"
  python ask-to-test/baseline/linux_guard.py python \
    ask-to-test/training-diversity/native_matched_diversity.py \
    --assets /path/to/public/assets --seed "$seed" --stage fit \
    --receipt "capture-${seed}.jsonl" > "fit-${seed}.jsonl"
done
```

[Independent recomputation](analyze.py), [summary.json](summary.json), four full native capture/free-score receipts and guards. Peak capture 2496–2500MiB, fits3316–3319MiB. Exact source SHA and fit quotas stored; no general language, unrestricted vocabulary, biological retention, or native online plasticity claim.
