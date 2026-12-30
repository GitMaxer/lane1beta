# Ask to Test — Wave5 independent HMCE/UKC verification, CPU seed 3739

**Qualified native run complete; causal acquisition advantage not demonstrated.** The source-only adaptive treatment does split the actual presented/SLL read geometry of these role-swapped examples compared with stock. Crucially, the matched-angle/source sham splits these too and obtains more correct held answers.

| Post-training, exact free target + learned EOS | Stock | Wave5 adaptive | Matched sham |
|---|---:|---:|---:|
| Train (16) | 8 | 7 | 7 |
| Held (8) | 0 | 1 | 2 |
| Both role-swapped answers correct (12 pairs) | 0 | 0 | 0 |
| First decision eventful (24) | 24 | 24 | 24 |
| Learned EOS (24) | 24 | 24 | 24 |
| Actual scored teacher positions (192 planned) | 184 | 186 | 178 |
| CA3 new rows (96 actual writes) | 8 | 16 | 16 |

All 24 pretraining target responses per treatment were incorrect. This is native teacher acquisition rather than access to answer-bearing source; the four arbitrary target badges do not appear in source text or BPE. The physical geometry arithmetic/owner join and actual EOS are separately qualified.

## Actual post-training role-swap opposing-target aliases

Near means cosine ≥0.985 among valid nonzero vectors; these are actual observed vectors at the source/CA3/physical/Mesh/SLL boundary, not reconstructed detached proxies. Each held row compares 4 pairs; train compares 8.

| Boundary | Stock held near | Adaptive held near | Sham held near |
|---|---:|---:|---:|
| Raw / actual CA3 q / selected q / actual CA3 SDR | 0 each | 0 each | 0 each |
| Physical presented input | 4 | 0 | 0 |
| Physical spikes (exact-equal / near) | 2 / 2 | 0 / 0 | 2 / 2 |
| Mesh activity | 2 | 3 | 2 |
| Decoder presented input | 4 | 0 | 0 |
| SLL read | 4 | 0 | 0 |

On the training role-swap pairs, SLL read near-alias stock 8/8 → adaptive 0/8 and sham 0/8; actual physical presented input stock 6/8 → adaptive 0/8 and sham 0/8. All first full-score hashes differed within each swapped pair, even when the predicted answer was unchanged. No treatment learned both members of any role-swap pair. More distinct CA3 rows/different firing/read vectors alone therefore do not establish independently acquired role-conditioned knowledge.

## Accounting and reproducibility

- Seed 3739, 3 same-pristine-owner arms, each 96 real lessons and 960 physical training ticks; 288 lessons, 2880 training ticks total. 548 scored teacher positions (184 + 186 + 178). Actual W applied norms 47.31178 / 47.27096 / 46.69494; doses not identical beyond count/tick budget.
- 157 free rollouts including four native stock wrapper parity cases and nine negatives; 1062 actual free physical ticks, 314 full 50,257-vocabulary native score receipts, 314 eventful. The 443 physical source/geometry joins are 155 scoped evaluation + 288 training. All three native arms restored exact pristine owner/W/clock, stock wrapper parity PASS.
- 20.0 minutes observed wall time; max RSS 1,030,888 KiB; PyTorch 2.14.1+cpu; CUDA unavailable. Native runtime digest 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71 and exact shared Wave5 donor file pins recorded in protocol.
- Raw receipt SHA256 `7b4b16a958daa0406fe1af2e05bbded49913d91e962ce3e3313d88c54ff1f5fa`; gzip round-trip verified. `audit-3739.json` contains independent streamed audit with split-wise and opposing-pair geometry measures. `raw-3739.log` empty (successful native exit).
- Source parser supplies both literal grammatical roles (not autonomous semantics); no answer is selected for geometry. Held sources simultaneously shift unordered pair group and grammar template, and have identical visible A/B on both participants, so this is deliberately challenging. No isolated claim about which shift caused error. One seed is not a replicated general result.

**Decision:** do not qualify adaptive typed geometry for native acquisition/role expression on this test. It changes read geometry, but nonsemantic angle-matched control does so as well; Mesh residual near-alias remains, and role-based causal target acquisition not obtained. Independent predeclared seed 3741 is available for a replication if resources permit.

For repository transport, lossless compressed stream is split into sequential parts `raw-3739.jsonl.gz.part-00` and `raw-3739.jsonl.gz.part-01`, each <48 MiB. Verify `sha256sum -c RAW-PARTS-3739.sha256`, then `cat raw-3739.jsonl.gz.part-* | gzip -t` and `cat raw-3739.jsonl.gz.part-* | gzip -cd | sha256sum`; the raw SHA256 must be the value above. For streaming audit of reconstruction: `cat raw-3739.jsonl.gz.part-* > reconstructed-3739.jsonl.gz`; run `./launch.sh --audit reconstructed-3739.jsonl.gz --out audit-reproduced-3739.json`. The audit's input-file SHA refers to its compressed bytes if audited directly as gzip; the underlying raw SHA is independently verified by the decompression command above.
