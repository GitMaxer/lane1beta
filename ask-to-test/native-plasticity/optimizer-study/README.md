# Prospective native readout optimizer comparison, after genuinely acquired A

Independent priority gate from [Issue #22 branch review](https://github.com/GitMaxer/lane1beta/issues/22#issuecomment-8135332611), current source `5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f`. Read-only source checkout, original public/synthetic lexical panel, 4×256 native Flat, complete 50,257 GPT-2 BPE vocabulary. All choices remain valid native candidates; no masking, forced token, forced EOS or source change. This is a readout-law intervention during actual B wave, **not** posthoc old W restore. Initial A source-sphere fit uses 8 real captured A-teacher events on 4 train cases only; A heldout is free generation, not training. With each seed select identical A acquisition and full pre-B owner before the one explicitly varied existing source optimizer, same B train four pairs/order, natural task modulation and physical learning routes (spiking + hippocampus), same source defaults for learning rate and RMS state parameters. Exact numerical owner and optimizer state reported before/after actual free evaluation; actual ticks and eventful updates must agree before comparing. Match semantic seed/state, not unmeasured raw draw equality if trajectories diverge.

## Prior causal hypothesis, source law, falsifiers

Previous native B repeatedly amplified the shared EOS column; diagnostic old norm and direction recover A but no B. The source introduces an existing optional per-column RMS optimizer with an aim to reduce frequency domination: [`spiking_language.py:45–94`](https://github.com/GitMaxer/lane1beta/blob/5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f/ziwago/cortex/spiking_language.py#L45-L94), defaults [`201–217`](https://github.com/GitMaxer/lane1beta/blob/5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f/ziwago/cortex/spiking_language.py#L201-L217), actual native update call [`978–991`](https://github.com/GitMaxer/lane1beta/blob/5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f/ziwago/cortex/spiking_language.py#L978-L991).

For actual readout feature `x` and native signed target-minus-softmax error `e_j`, SGD applies `ΔW_j=γ x e_j`. RMS uses `s_j←.99 s_j + .01 (||x||²/d) e_j²`, `ΔW_j=γ x e_j/(sqrt(s_j)+1e-4)`, initialized zero at first use. This is a per-column adaptation (not the same as import of a conventional per-parameter optimizer). At the same first credit, predicted ratio of actual proposed step norms is `1/(sqrt(s_j)+ε)`. It can greatly **increase** step size under the existing source gain when cold, especially because the squared-gradient average divides by feature width; do not assume RMS always gives a smaller magnitude or poor behavior universally. Actual peer result may diverge if subsequent physical/weight state changes. Full state export includes optimizer vars, and explicit RMS state fingerprint is separately logged during read-only eval; dynamic-only snapshot omits optimizer state, no claim of learning rollback through that path.

Primary references [PyTorch RMSprop](https://docs.pytorch.org/docs/stable/generated/torch.optim.rmsprop.RMSprop_class.html), [Weight aligning, Zhao et al. CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhao_Maintaining_Discrimination_and_Fairness_in_Class_Incremental_Learning_CVPR_2020_paper.pdf), [Weight normalization, Salimans & Kingma 2016](https://proceedings.neurips.cc/paper/2016/hash/ed265bc903a5a097f61d3ec064d96d2e-Abstract.html). Comparable classifier norm bias motivates test, does not transfer accuracy claims into a native lexical organism.

Predeclare criteria: A retained exact/(previously acquired exact); B free content+spontaneous EOS (including novel B heldout); first token correctness/rank, immediate EOS, repeated/budget cases; actual target columns including shared EOS norm/direction and per-update delta, optimizer state and native physical work. Lower onset EOS or changed ranks without correct completed responses is a negative learning result. A single observed pattern is not proof of broad language or hardware independence. No tuning on heldout.

## Completed real paired native results (03:32)

All four guards exit0. Two seeds, exact initial owner, A-fit W, pre-B owner and B-update physical tick addresses equal within pair. Actual 8 eventful B credit updates/16 physical ticks for **each** arm, same matched B teacher tasks, actual chemistry/routes; no forced draws. Independent seed71 A acquired6/6 incl2 heldout, seed83 A acquired5/6 incl1 heldout. Full post-B owner and explicit optimizer state unchanged by free evaluation. Current-main default SGD result matches prior P0 baseline.

| Seed | Native optimizer | Total applied readout Δ L2 sum | Final EOS column norm | Retained A exact | B exact | B heldout exact | All A+B immediate EOS |
|---|---|---:|---:|---:|---:|---:|---:|
| 71 | SGD | 2.322399 | 1.775898 | 0/6 | 0/6 | 0/2 | 12/12 |
| 71 | RMSProp | 236.838959 | 46.642067 | 0/6 | 0/6 | 0/2 | 10/12 |
| 83 | SGD | 2.320634 | 1.880723 | 0/5 | 0/6 | 0/2 | 12/12 |
| 83 | RMSProp | 236.007893 | 50.695427 | 0/5 | 1/6 | 0/2 | 8/12 |

**Actual cold first-target movement is enormous and mechanistically accounted for:** same first orange target10912, seed71 SGD .28788295 versus RMS32.10424042 (111.518379×); independent source denominator predicted111.518388× from recorded RMS state. Seed83 SGD .28805310 vs RMS32.10444641 (111.453225×), predicted111.453227×. Total actual applied motion approximately102× and102×. EOS final magnitude is ~46–51, not near source radius1. Old A columns also move on the non-target errors (first RMS update old A norms .912 and .892 for seed71); native RMS is not a class-frequency-preserving guarantee. RMS reduces A+B immediate EOS 24/24→18/24, but five of six resulting nonempty answers are wrong, the sole correct B is familiar train1-purple on seed83; **0/4 B heldouts, 0/11 acquired A retained**, no improved continual learning. B median first target rank SGD4→RMS3/2.5; rank improvement is not sequence success. No default changes. [Independent recomputation](summary.json), raw seed71 [SGD](seed71-sgd.jsonl.gz)/[RMSProp](seed71-rmsprop.jsonl.gz), seed83 [SGD](seed83-sgd.jsonl.gz)/[RMSProp](seed83-rmsprop.jsonl.gz); each terminal guard and actual per-update selected token norms/cosines/EMA retained.

Next causal candidate: source RMS direction but one scalar per actual native credit so proposed rank-one L2 equals the same-input stock SGD L2, preserving actual native EMA and all competing columns. This is a separate **matched-energy readout law** (different gain, not source default) to separate initial amplification from per-column relative directions; no tuning to heldout, do not claim retained behavior if only EOS rate drops. Then separate tangent/retraction and train-only A feature orthogonality controls, no EOS-specific masking.

Reproduce exact current source with public assets:

```bash
export PYTHONPATH=/path/to/pinned/source
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 71 83; do for opt in sgd rmsprop; do
 python ask-to-test/baseline/linux_guard.py python ask-to-test/native-plasticity/native_optimizer_ablation.py --assets /path/to/public/assets --seed "$seed" --optimizer "$opt"
done; done
python ask-to-test/native-plasticity/analyze_optimizer.py
```
