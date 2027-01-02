# Stage54 — CPU/T4 at actual 8×512 physical geometry

**Result:** complete independent native acquisition on CPU and actual free Tesla T4, same pinned runtime `c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a`, seed1979, initial weights exact, matched lesson order, 4,096 physical pyramidal neurons (4× larger than Stage51). CPU Torch2.14.1+cpu, GPU Torch2.14.1+cu130; GPU source checkout `94537640f7abac1e5a044fd134093d5675f21ede`, runtime hash and cases exact. The three prior transient GPU device boundary fixes and measured post-wave1 salience device correction were used only in GPU worker (not production/default). Actual post-wave1 dense CA3 CUDA / sparse and salience CPU; migration hashes exact and two allocations colocated with query. No CPU fallback.

| Matched measure | CPU | T4 |
|---|---:|---:|
| native training ticks | 360 | 360 |
| scored updates by wave | 24/24/22 | 24/24/24 |
| full-panel eventful | 16/16 | 16/16 |
| exact target + EOS | 10/16 | 10/16 |
| physical training wall seconds | 64.85 | 51.79 |
| free panel wall seconds | 84.95 | 63.86 |

**Same accuracy hides different behavior:** exact native decision sequences 12/16, rank sequences 12/16, physical ticks 14/16; all 32 paired read feature hashes differ. Four cases differ: unseen bowl role0 active and passive, both context alternatives swap correctness (CPU target rank2/1, GPU1/2). Sparse CA3 bank and physical clock exact on all three waves, W and dense bank hashes differ on every wave; wave3 scored updates diverge. This is stronger evidence of scale-dependent *numerical/runtime behavioral sensitivity* than Stage51's small geometry exact 16/16 decisions. It does not isolate hardware from Torch build or prove an adaptive hardware-dependent script. Near-boundary rank inversion and new learning trajectory differences are both plausible; isolate via paired same-acquired-weight inference and matched CPU/CUDA backend controls before assigning cause. Timing is descriptive across different hosts and builds, not a pure speedup benchmark.

Actual total 32 free observations / 294 evaluation ticks / 720 train ticks / 142 scored updates, zero partial failures, terminal owner rollback exact on both panels. CPU guard exit0 peak968MiB; GPU process guard exit0 wall171.218s peak2046MiB host RSS, device peak638.08MiB. Official free T4 own runtime deleted and zero active runtimes after cleanup. No charge/production change. `audit.py`, compressed raw streams, guard and sanitized GPU receipt reproduce the table. `sha256sum -c SHA256SUMS` verifies evidence.

### Localization addendum from the actual full-vocabulary rank receipts

The four changed observations share a structure: each unseen-object role pair collapses to **one** actor on CPU (winner ID5335) and also to **one** actor on T4 (winner ID3271), but the actor identity switches. On active and passive paraphrases alike, role0 target margin CPU −0.085189 → GPU +0.288083 and role1 +0.095601 → −0.278543 (all actual first read frames ticks363–366 on both). Neither backend solves the paired roles here; equal accuracy is not a robust identity relation. This motivates same-owner physical inference next, and ultimately a relational specificity intervention that separates the two roles without conditioning the output on targets.
