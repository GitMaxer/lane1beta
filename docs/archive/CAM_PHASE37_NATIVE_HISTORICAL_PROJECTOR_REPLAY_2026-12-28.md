# CAM Phase XXXVII — Native historical event replay at the readout

Research only, parent 0fc62cde5c0dfdcaaf3cd4cfd0dfbb88b3206a56. XXXVI's memorized mistake gate was not better than matched sham. Here test actual captured old cortical event representations and independent readout-only replay, not reconstructed text or fake physical sleep.

## Scientific rationale

- [Replay of procedural memory is independent of the hippocampus](https://www.nature.com/articles/s41593-026-02362-5) (Nature Neuroscience 2026): motivates isolating pathways and treating replay content separately from number of events. No claim that our readout-only operation reproduces biological sleep.
- [Human hippocampal replay prioritizes weakly learned information](https://www.nature.com/articles/s41467-018-06213-1) (Nature Communications 2018), [post-learning replay biased by reward-prediction signals](https://www.nature.com/articles/s41467-025-65354-2) (2025), and recent [time, but not reward, replay prioritization](https://www.biorxiv.org/content/10.64898/2026.06.10.731494v1.full.pdf) (2026 preprint): compare error, recency and uniform rather than assuming any is universally beneficial.
- [Provable effects of data replay from feature learning](https://proceedings.mlr.press/v300/ding26b.html) (AISTATS 2026), [Heads collapse, features stay](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9b9521a6c8ead802f1b5dbd8cca34918-Abstract-Conference.html) (ICLR 2026) motivate testing actual historical readout accuracy and current live behavior separately. [Continual-learning rules shape representational drift](https://arxiv.org/abs/2608.16141) (2026 preprint) warns against conflating stale features with current representations.

## Actual mechanism and experiment

Exact scoped actual native old training event capture: on observed eventful fork-teacher receipt, record owning loop's actual projector input, exact FP32 bytes, target token from declared old curriculum, source tick IDs, context digest, native logit digest, architecture/vocabulary/source/manifest. No decoder-axis transformation or hidden model. Bounded owner-local bank ≤128 records. Repeated new actual native wave proceeds normally with identical old history. Three seeded tiny Flat owners contain 43/43/44 =130 historical records, 268,320 exact FP32 feature bytes only (no overall owner RSS/storage claim).

After native new training, exact disposable idle owner and unchanged historical source bank/vocabulary verified. Actual native `learn_batch` without outs_window gives **readout-only** local writes, with 0 physical ticks and 0 mesh credit ticks; quiescent prediction receipt required and exact protected owner state compared excluding native projector/local last-read fields and update counter. Uniform fixed shuffle, highest current historical CE loss, loss divided by sqrt(1+already selected target count), or recency. Equal 16 successful, distinct historical event updates per owner/arm (48 updates per arm across seeds, 192 actual local replay writes total). Explicit no-replay baseline. No historical feature regarded as actual current physical cortical observation. Current representation moved: temporal encoder Frobenius drift .0274–.0289, mesh encoder .1008–.1140 since old anchor. All historical event inputs and targets, replay selection and exact rounded native W updates independently reconstructed from recorded source and current logits. Matched actual native physical new exposures confirmed.

## Results

Historical 130 stored features, before replay: 94/130 correct; sample-weighted historical mean CE 1.37973.

| Native readout-only arm | Historical correct after /130 | Historical mean CE | Live old conditional correct /72 | Live old free correct /24 | Live new conditional correct /102 | Live new free correct /36 | Live fresh conditional correct /66 | Live fresh free correct /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No replay |94|1.37973|33|4|39|2|24|2|
| Uniform |100|1.28296|34|4|39|2|23|0|
| Error priority |104|1.26299|38|5|43|3|26|1|
| Balanced error |103|1.29131|33|4|38|2|22|0|
| Recent |102|1.26736|33|4|40|2|24|0|

Error priority best aggregated historical loss/accuracy and native old/new/fresh conditional in these three tiny fixtures. Compared with no replay it adds 10 correct historical feature rows and +5/+4/+2 live conditional positions, +1 old and +1 new free answers, but **loses one fresh free answer**. All arms zero both-correct free fork pairs. Not statistically robust across independently novel data and not strong general speech improvement. Historical and live scores are different tasks; do not claim physical NREM, decoder retraining from unobserved evidence, or preserved semantics. No G3, GPU or production. Next: test projected local replay correction with explicit protection of actual new observed feature subspace; investigate representation drift and balanced source budgets rather than relying on replay alone.

## Artifacts

- `cam_phase37_historical_projector_replay_2026-12-28.json.gz`: raw actual native training/readout replay/physical eval, SHA256 `71696a9f5ca78ee928d14061e39c5cba832e4dc929dc1593ab1b4bd23ea55b78`.
- `cam_phase37_historical_projector_replay_audit_2026-12-28.json`: independent source and native readout reconstruction SHA256 `f0bdf484cd0161171baa56f70144ba4abe949fc93ded96bbdfa0b8c142b17c50`.
- Runtime source SHA256 `7248a26e854b82ba8b57ae9b6eddecdd196d95f1abea87fa17807c228b101634`.
- Reproduce `python -m tools.probes.cam_native_phase37 --out /tmp/phase37.json`; `python -m tools.probes.cam_phase37_audit --input /tmp/phase37.json --out /tmp/phase37audit.json`.

## Regression gates
- CPU contracts + all CAM tests: **3300 passed**, 8 skipped, 15 subtests passed (326.98 s).
- NightLab/native generation: **1007 passed** (82.93 s).
