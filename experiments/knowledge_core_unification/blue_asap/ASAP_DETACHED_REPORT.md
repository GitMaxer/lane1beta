# ASAP — detached operation utility and causal budget prototype

Baseline reference shared b919dcfc, Blue 639fc095. This package is a mathematical controlled synthetic decision problem, not connected to the native Flat/HKB/CA3/MESH runtime. **Zero native physical ticks.** Budget units are abstract evidence acquisitions, not measured energy, FLOPs, latency or spike events. Each of six simulated operations receives a fresh noisy observation; the simulator explicitly rewards operation-relevant evidence, so this is a positive control for a learnable signal, not proof that the real organism contains it. Source-disjoint RNG groups and a weakened diagnostic shift in HELD are used, not natural-language source or role generalization. No causal native learning, acquired-fact retention, free generation or EOS result. Integration remains NO-GO absent actual physical paired evidence.

## Methods
8 worlds, each 180 FIT cases, 120 CAL, 240 HELD (half diagnostic shift). First observation has 8 candidate logits, six noisy continuous conflict diagnostics and independent chemistry. Six named actions model expanded HKB, nearby attractors, role links, alternate path, CA3 rules, fact checking. A pass uses its preceding logits and observed state. Each action/depth gets a ridge fit from FIT counterfactual utility = actual correct-answer change + 0.1 log-score gain − 0.015 abstract cost. At inference, no correct target in controller features: truth enters only simulated stochastic environment and evaluation metric; unit test replaces observation stream with fixed observations and changes evaluation target without changing actions. Dp/NE/5HT/energy change compute price only, independent of target/confidence/evidence. No learning at held. CAL chooses price from registered finite grid, source disjoint; online budget debt correction and remaining horizon force precise 2 mean passes. This permits 1–3 passes with no future-case observations. Strong control fixedop2 uses exact same learned observed operation score but fixed depth 2. Fixed1/3 are budget endpoints, not matched. All matched arms perform exactly 3840 observation acquisitions over 1920 cases. Policy overhead not measured and budget equality assertion limited to those acquisitions. Confidence is raw max softmax, not calibrated; ECE reported.

## Results (held)
| policy | correct/1920 | complex/1064 | simple/856 | acquisitions |
|---|---:|---:|---:|---:|
| fixed1 | 1389 | 574 | 815 | 1920 |
| fixed2 | 1284 | 536 | 748 | 3840 |
| fixed3 | 1212 | 510 | 702 | 5760 |
| fixed2 random op | 1283 | 540 | 743 | 3840 |
| random depth / fixed op | 1316 | 553 | 763 | 3840 |
| random depth + op | 1323 | 563 | 760 | 3840 |
| adaptive depth only | 1336 | 573 | 763 | 3840 |
| fixed2 learned operation | 1541 | 769 | 772 | 3840 |
| adaptive depth + operation | 1543 | 757 | 786 | 3840 |
| adaptive depth + operation + chemistry | 1522 | 738 | 784 | 3840 |

Adaptive op is useful against generic fixed and random actions. **Adaptive depth does not qualify versus strong fixed-depth learned operation** (1543 vs 1541, wins only 3/8 worlds). On shifted 960 cases, adaptive 745 vs fixed-depth learned 751. Complex adaptive 757 vs 769; simple improves 786 vs 772. Adaptive action has 278 improving/124 harmful extra passes; strong fixed-depth 310/158. Chemistry reduces accuracy and has no independent benefit; synthetic chemistry is independent by construction, so no physiology inference. ECE mean 0.222 adaptive vs 0.225 strong fixed-op; calibration not sufficient. Adaptive depth-only underperforms first-pass-only despite matched 2-pass budgets of other arms. Final conclusion: operation choice can exploit real observed gain *if the observations provide actionable diagnostics*, but depth learning and chemistry require stronger evidence. No claim for role/context transfer or native retention. Previous nonpaced version was pilot, not counted here.

## Reproduce
```bash
cd blue_asap_controller
OPENBLAS_NUM_THREADS=1 python asap.py > receipt.json
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_asap.py
```
Raw per-world aggregate counts in receipt.json, summary.json. Python 3.12.16/NumPy 2.3.5. No external data or paid compute.

