# V29 — full public BPE ordered-role transfer, independent on-policy acquisition

Started ~01:27 UTC. V27 simple color query had negative retention.
Use same pinned public tokenizer, actual full native Flat 2×128
constructor, SLL-only explicitly restricted 287 output candidates.
Actual BPE oracle verified 74/74 observations across two fresh owners
(37 per owner), including 32 handcrafted train/holdout prompts and
5 Unicode checks. No external model, weights or private corpus.

Each of 2 train and 2 holdout object-pair families per stage contains
two asked objects and both color assignments, so switched assignments
have exactly identical real BPE token multiset and different target
ID. Heldout uses distinct nouns and two question templates. Train
only actual eventful teacher features. For new stage also collect a
separate actual bounded greedy free trajectory from frozen old W.
Observer never receives target, strict native evaluator uses fixed
neutral reference. Only after full owner rollback attach explicit
training label at actually observed eventful gold-matching prefix.
Wrong/off-target continuation is excluded, unobserved EOS never
fabricated. Compare teacher and free on intersection of observed
positions, retaining each path's own actual feature tensor; never
restore free state into teacher path or claim cross-path equivalence.

## Actual fresh panel
Seeds 751/757. 32 actual teacher acquisitions, 192 teacher
distribution ticks plus 160 paid exploratory physical ticks =352,
16 independent free acquisitions =128 native physical ticks.
32 new teacher labels; 16 actual free matching labels (all first
positions; remaining 16 observed wrong-prefix positions excluded).
All 16 common first feature tensors happened to be equal on this
research receiver. Not a current-main state/clock equivalence or
cross-path reuse authorization. Compact statistics clean rebuild
bit equal on both old/cumulative fits. 208 heldout free rollouts,
2207 physical ticks, zero eventless. Total acquisition plus free
evaluation physical ticks **2687**.

| Arm | Old exact /16 | New exact /16 | both orders |
|---|---:|---:|---:|
| untrained |0|0|0|
| old fit |3|N/A|0/8|
| new-only |0|3|0/16|
| cumulative |0|1|0/16|
| protected |3|0|0/16|
| matched teacher |0|0|0/16|
| matched independently executed free |0|0|0/16|

Both protected solves explicitly abstained (unfinished margin
residual .119834/.209394), restoring old W; not successful constrained
assimilation. Across all arms 103/104 same-bag paired first decisions
invariant, including all trained arms, zero pairs both correct.
This falsifies the hypothesis that more complete training captures or
on-policy first-position features alone repair role binding. EOS
not learned on matched paths because none of the new correct first
tokens were executed by old W; no hidden forced EOS or score edit.
Actual paired label-position budget matched; acquisition costs
different and fully paid, no efficiency claim.

3 focused tests for prefix/discarded/EOS, own tensor identity, exact
same-BPE bag fixture. Next V33 input-only repeated-query anchor before
native transmit (matched angular sham), not direct answer routing.

```sh
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_on_policy_rehearsal.py
python tools/probes/deep_research_v_public_roles.py --assets /tmp/lane-public-gpt2 --seeds 751 757 --train-count 2 --holdout-count 2 --output-dir /tmp/v29
```
Sources: [HF GPT2 tokenizer assets](https://huggingface.co/openai-community/gpt2/tree/main);
[Google Sleep](https://arxiv.org/abs/2606.03979) motivates on-policy
distillation, but this experiment only attaches external explicit
labels to verified native prefix states, no teacher model or RL.
