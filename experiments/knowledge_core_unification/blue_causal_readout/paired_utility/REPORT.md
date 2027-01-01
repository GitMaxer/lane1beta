# BLUE — learned paired-operation utility (detached qualification)

A compact receipt and decision module separate from the prior ASAP runtime. Protocol consumes observed pre-action features and actual paired labels (full content, natural EOS, contiguous correct prefix, measured dose/work). Paired candidate arms must include every registered operation, identical snapshot and target, and exactly identical +1 work/tick budget. Duplicate evidence and overlapping FIT/CAL/HELD source IDs fail closed. FIT ridge predicts observed quality improvement less cost. Action selection sees only pre-action features and depth; ties or no margin over the registered reread explicitly fall back to reread. No oracle operation ID or target is an inference feature. CAL activates adaptive depth only if every independent CAL source improves both cost-adjusted objective and full completion relative to **fixed-depth same fitted operation controller**; CAL selection ties refuse. Qualified policy falls back to fixed depth if refused. Real receipts would need validated content and exact physical provenance beyond this abstract consumer.

Synthetic fixture: two-token classification plus separate termination event (only exact content **and EOS** qualifies). Quality=full exact+EOS + .25 contiguous-prefix-fraction; net subtracts .025/extra acquisition. EOS alone earns nothing. A synthetic operation-relevant signal is explicitly generated for the suitable action; chemistry not included. No biological inference. Six action names correspond to HKB, attractor, role, trajectory, CA3, fact; generic reread registered seventh action. Each step uses prior logits plus new independent stochastic evidence, with history as observed feature. Simulator and evaluation use the target to generate observation/measure outcomes, but inference features do not; unit test confirms target permutation does not affect inference with observables held fixed. 8 worlds, each two FIT sources (200 cases, all history/action paired), two CAL (128), two independent HELD (192, half weakened diagnostic signal). All CAL gates independent of HELD.

| Policy | full content plus EOS /1536 | EOS /1536 | abstract acquisitions |
|---|---:|---:|---:|
| Single |748|1146|1536|
| fixed generic reread |629|1051|3072|
| fixed2 same learned operation controller |831|1195|3072|
| triple same controller |879|1221|4608|
| adaptive depth + learned operation |927|1259|3072|
| adaptive with permuted observable diagnostic fields |651|1022|3072|

Adaptive full completion +96 absolute (+6.25 pp) vs strong fixed2 same controller, wins 7/8 worlds. Complex 392/915 vs333/915; simple 535/621 vs498/621. Net utility 1179.1 vs1072.1; adaptive depth counts 549/438/549. 440 refusal observations and 112 forced-budget events (may invoke genuine registered generic reread, not imaginary cost). All 8 CAL gates enabled. Sham is fixed field permutation, not post-hoc held fit. Exact equality refers to **abstract acquisitions**; no native tick, model FLOP, runtime, quantitative energy or hardware claim. No actual free language, role transfer, memory retention, or causal native gain. The synthetic fixture deliberately provides action-selective diagnostics; it is a controlled positive qualification of the decision protocol only. Native integration remains unqualified and must use actual paired trials, observed features and physical budgets.

Reproduce: `OPENBLAS_NUM_THREADS=1 python paired_utility.py > receipt.json`; `OPENBLAS_NUM_THREADS=1 python -m unittest -v test_paired_utility.py`. Python 3.12.16/NumPy 2.3.5. Zero native ticks.

