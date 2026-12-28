# Actual acquired A with resident memory: isolated native SWR write vs read-only
Exact main pin `5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f`. CPU seed137, 4×256 native public BPE, all50,257 candidate IDs. Unlike earlier W-fit-only retention probes, first perform existing **native hippocampus+dendritic A training** on four actual train prompts: 40 whole-organism physical ticks, 4/4 actual terminal memory stores and 4/4 dendritic pairs, 0 spiking W updates, W bit-exact untouched. Then train-only native captured feature/source-sphere W fit after memory store (full vocab, not biological SLL acquisition), actual free acquisition A6/6 including heldout2/2; B0/6. Main source exact, no private assets or changes. 

Predeclare matched pure native hippocampal SWR windows (3) on same full fitted owner, one arm read-only native replay selection with no writes, other actual native apical writer with same selection. Use native strict provenance-only transition policy (ordinary A stores no explicit chronology, hence no CA3 sequence transitions should be invented). Actual whole-organism clock does not advance in this isolated experiment; **not physiological sleep** and not training replay mask. Evaluate actual free A/B immediately after, then existing native spiking+hippocampal B wave (same four train rows) and exact eval rollback. Both arms restore exact full pre-SWR owner from same snapshot. 

## Actual seed137 results (04:15 Sofia)
Native read-only and writer selected [0,1,2,3] each ×3, all3 post-window native hippocampal RNG hashes exact matched; all windows exact W/bank/physical clock, no forced logits/teacher in evaluation. Actual writer apical weights changed each window, cumulative 8→16→24 actual updates, 12 actual valid episode writes (same 4 resident episodes repeated). Sham zero apical writes, no apical change. Strict sequence 0/9 accepted in writer (unattested chronology), no invented transitions. Both preserve all acquired A immediately, but writer changes the actual first-position feature SHA in **12/12** free cases and all six A first-score margins decrease .0071–.0300; same decisions12/12. 
   
| Actual arm | A retained after SWR | B exact after SWR | Native B actual scored / physical ticks | Native W applied Δ norm-sum | A retained after B | B exact after B | Immediate EOS after B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Read-only |6/6|0/6|8 /40|2.527643|0/6|0/6|12/12|
| Native writer |6/6|0/6|8 /40|2.531085|0/6|0/6|12/12|

Actual B training stores four resident episodes each arm. Different W hashes after B, all actual first feature hashes still differ12/12; final decisions identical12/12, A first rank2 across both arms and margins negative. The real apical memory-directed write acts on native representation (not a no-op), but **does not protect already acquired A nor cause B learning** under this single pre-B isolated schedule. Combined24/24 outputs premature EOS after B. 120 real physical training ticks across A store and both B arms, 504 recorded evaluation ticks: 120 baseline +120 after each SWR +72 after each B =504 actual whole-organism eval ticks. Exact eval owner after each panel. Guard exit0 peak1038.1 MiB. No full sleep/REM intervention and no test of interleaving A/B during training. 

[Sleep prevents catastrophic forgetting in spiking neural networks (2022)](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1010628) and [Sleep-like unsupervised replay (2022)](https://www.nature.com/articles/s41467-022-34938-7) motivate actual interleaved old/new replay in distinct network/learning tasks. Their mechanism should not be inferred for this apical-only isolated SWR. Future independent matched replay timing (interleave B or genuine whole-organism sleep/wake recovery), measured actual replay and both retained and novel free skill, with same acquired identities and explicit clock/accounting. One independent seed, no positive learning evidence, no source modification.

[Actual probe](native_acquired_swr.py), [raw](seed137.jsonl.gz), [independent summary](summary.json), [analyzer](analyze.py), [guard](seed137.stderr). Reproduce on pinned source:
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python ask-to-test/baseline/linux_guard.py python ask-to-test/acquired-swr/native_acquired_swr.py --assets "$PUBLIC_BPE" --seed 137
```
