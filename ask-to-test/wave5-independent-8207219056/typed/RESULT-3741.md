# Ask to Test — Wave5 independent HMCE/UKC verification, controlled seed replication 3741

**Qualified native run complete; causal acquisition advantage not demonstrated, in agreement with the predeclared 3739 experiment.** Frozen protocol, same source inventory with strictly independent held unordered groups and held grammar template, same three treatments, same count/tick budget, no seed swapping or hyperparameter changes. New native pristine owner and typed atlas seed; this tests across seeds on the fixed prospective cohort, not replication on additional source identities.

| Post-training exact free target + learned EOS | Stock | Wave5 adaptive | Matched sham |
|---|---:|---:|---:|
| Train (16) | 5 | 4 | 8 |
| Held (8) | 3 | 2 | 2 |
| Both role-swapped answers correct (12 pairs) | 0 | 0 | 0 |
| First decision eventful (24) | 24 | 24 | 24 |
| Learned EOS (24) | 24 | 24 | 24 |
| Actual scored teacher positions (192 planned) | 178 | 187 | 180 |
| CA3 new rows (96 actual writes) | 8 | 16 | 16 |

All 24 pretraining target responses per treatment were incorrect. Hidden labels remain absent from source bytes and BPE IDs. Distinct actual CA3 memory rows increase, yet adaptive does not beat either stock or sham on held expression.

## Actual post-training role-swap opposing-target aliases

Near means cosine ≥0.985 among valid nonzero vectors; these are actual observed vectors at the source/CA3/physical/Mesh/SLL boundary, not reconstructed detached proxies. Each held row compares 4 pairs; train compares 8.

| Boundary | Stock held near | Adaptive held near | Sham held near |
|---|---:|---:|---:|
| Raw / actual CA3 q / selected q / actual CA3 SDR | 0 each | 0 each | 0 each |
| Physical presented input | 2 | 0 | 0 |
| Physical spikes (exact-equal / near) | 4 / 4 | 2 / 2 | 0 / 0 |
| Mesh activity | 4 | 2 | 0 |
| Decoder presented input | 2 | 0 | 0 |
| SLL read | 2 | 0 | 0 |

Training role swaps: SLL read near-alias stock 6/8 → adaptive 0/8 and sham 0/8. Physical presented input stock 6/8 → adaptive 0/8 and sham 0/8. Sham training physical spikes contains two zero-norm pair observations; excluded from its cosine denominator, as explicitly recorded in audit. All eventful first full-score hashes differed within swapped pairs; predicted role-conditioned label often remained incorrect. No treatment learned both members of any role-swap pair.

## Accounting and reproducibility

- Fresh independent seed 3741, three same-pristine-owner arms, each 96 real lessons and 960 physical training ticks; 288 lessons, 2880 training ticks total. 545 scored teacher positions (178 + 187 + 180). Actual W applied norms 46.87983 / 47.47375 / 47.09639 (not identical biological dose).
- 157 free rollouts including four native stock wrapper parity cases and nine negatives; 1135 actual free physical ticks, 314 full 50,257-vocabulary native score receipts, 314 eventful. The 443 actual source/geometry/native joins are 155 scoped evaluation + 288 training. All three native arms restored exact pristine owner/W/clock, stock wrapper parity PASS.
- 20.25 minutes observed wall time; max RSS 1,021,660 KiB; PyTorch 2.14.1+cpu; CUDA unavailable. Native runtime digest 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71 and exact shared Wave5 donor file pins recorded in preregistration. Preregistration SHA256SUMS passed again before launch.
- Raw receipt SHA256 `57ffe7205254d9c7103eb5130604e91d099fdb7dd218112c295b4bf63df981d7`; `audit-3741.json` contains independent streamed audit with split-wise and opposing-pair geometry measures. `raw-3741.log` empty (successful native exit).
- Repository transport uses sequential compressed parts `raw-3741.jsonl.gz.part-00` and `raw-3741.jsonl.gz.part-01`, each <48 MiB. Verify `sha256sum -c RAW-PARTS-3741.sha256`, then `cat raw-3741.jsonl.gz.part-* | gzip -t` and `cat raw-3741.jsonl.gz.part-* | gzip -cd | sha256sum`; raw SHA must be as above.
- Source parser supplies both literal grammatical roles (not autonomous semantics); no answer is selected for geometry. Held sources simultaneously shift unordered pair group and grammar template, identical visible A/B on both participants; no separate attribution of either shift. Controlled across seeds, not across multiple source cohorts.

**Decision:** no qualified evidence of an adaptive-specific advantage in role-conditioned free expression. The geometrical reduction in near-alias read vectors repeats but sham also exhibits this effect and performs better on training, equally on held in seed3741. See paired seed synthesis.
