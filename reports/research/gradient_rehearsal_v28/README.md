# V28 — gradient-scored whole-sequence rehearsal on actual SLL events

Started ~01:20 UTC. Motivated by the newly verified Google Research
[October 27 2026 report](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/)
and original [Language Models Need Sleep, arXiv:2606.03979v2](https://arxiv.org/abs/2606.03979),
especially section 3.4 on gradient-based selection of synthetic
rehearsal and controlled diversity. The paper's Transformer/Hope
parameter growth, teacher distillation, self-generated dreams and
RL are not implemented here. Lane has its own SWR/DA mechanisms:
this small comparator acts only on detached local SLL readout after
actual native teacher-event acquisition.

For an observed capture X with centered one-hot Y and W frozen at
the old fit, compute local mean gradient g=Xᵀ(XW-Y)/n. Compare
norm, cosine to mean gradient from separate labeled training
reference families, and greedy aligned-but-diverse
`score(i)=cos(g_i,g_ref)-.25 max(0,max_j cos(g_i,g_j))`.
No recurrent derivative, native physiology sign, synthetic dream
or future target free rollout used. Selection rejects reference/pool
family overlap, duplicate receipt, different coordinates, missing
eventful rows or unequal event/tick budgets. Calibration families
are never included in the selected replay update.

3 fresh synthetic native SLL owners, 10 old train sequences per seed,
6 new pool sequences per seed, 4 distinct reference sequences per
seed; 18/18 old baseline free exact. **540 actual teacher physical
ticks** (270 old,162 pool,108 reference). Every matched arm fits all
old plus 4 complete pool sequences; 12 selected eventful positions
per seed, equal original tick 36. Three independent random controls,
norm, alignment and diversity; full-pool upper comparator uses 6
sequences, so higher fit inventory. No claim of acquisition savings:
all pool/reference captures charged to every arm, and the detached
statistical fit does not execute extra native physical ticks.
Actual native free evaluation 270 rollouts including old baseline,
2934 physical ticks, learned EOS all, no eventless decisions.

| Arm | Old exact /18 | New exact /18 |
|---|---:|---:|
| random0 |17|18|
| random1 |17|17|
| random2 |17|17|
| norm |17|17|
| alignment |17|17|
| aligned+diverse |17|17|
| full pool (6 vs 4) |17|18|

Gradient selection failed to improve beyond matched random. Near
ceiling synthetic fixture, 1 prior retention loss across all arms.
No production sleep selection, no full language or G3 claim. 2
focused selection tests, plus native full free/teacher receipts.
Do not promote merely because Google reports success on a different
model/dataset. A future study needs harder public-BPE families,
heldout color/distractor/role transfer, controls exactly charging the
extra reference acquisition, and gradient residual from observed
on-policy native sequences (no fabricated answers).

```sh
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_rehearsal_selection.py
python tools/probes/deep_research_v_gradient_rehearsal.py --seeds 733 739 743 --output-dir /tmp/v28
```

Other verified January-next directions for ongoing 10-hour cycle:
- [LIF Recurrent Memory, ICML 2026](https://proceedings.mlr.press/v306/liu26do.html):
  small recurrent microcircuits; compare to native LaplaceBank
  V17 order/delay without assuming paper operation savings transfer.
- [Timestep-scalable neurons, ICML 2026](https://proceedings.mlr.press/v306/ye26k.html):
  more ticks can hurt training; test V27 full native BPE controlled
  matched tick budgets and stable physical clock before any new rule.
- [Bullet Trains, ICML 2026](https://proceedings.mlr.press/v306/morrill26a.html):
  associative event scan for continuous hard-reset SNN; native Lane
  chemistry, delayed synapse, stochastic and per-tick telemetry
  prohibit skipping ticks without whole-state exactness. Start from
  a detached scalar/leaky interval reference, not a production scheduler.
