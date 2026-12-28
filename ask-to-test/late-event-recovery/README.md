# Late-event/no-Mesh causal recovery: exact prior acquired owner
Source pin `a1666d01d7dfccb0d9ec6ebb15177b300e8a4844`, native 16×1024, CPU seed131, real public BPE, 5 registered output candidates, no private checkpoint/corpus. Reconstruct prior [factorial](../factorial-roles/README.md) actual native event-vector FP64 Gram/cross/counts in exactly original order; initial full runtime, nonW and W exact, feature SHA validated and reconstructed **prior fitted full owner SHA exact** `0cfe3f0e8a0f5e9c876726bfd4924effdf1630f02d482ac099a093336b11a194`. No new fitting, no update or mask on inference. The preceding [novelty study](../novelty-factor/README.md) observed nine late no-Mesh failures, all seed131 and first token already committed. Include all nine; deterministic same-family matched prior exact successful prompts (prefer same novelty cell, same scene, stable key ties), no replacement. **Retrospective case-control**, not prevalence or an unbiased heldout accuracy estimate. 

Predeclare actual public native greedy max3 tokens, same consistent query path, existing recovery cap0/1/2/4. Native recovery is a bound on sequential extra cortical presentations *only if final zonal event absent*; no force-stop or synthetic logits. Capture actual score/feature/query/first decision, Life.present returned physical window tick/active zones/zonal spikes and actual Mesh winners; exact full fitted owner/nonW rollback per cap, valid snapshot budget. Cap1 must exactly reproduce all18 prior committed IDs, finish reason, and physical ticks (confirmed). Hypothesis: the late failure is a bounded physical event latency, not loss of content; cap2+ might recover actual learned EOS but not repair wrong first token. 

## Actual results (04:02 Sofia)
72 real generation evaluations, **351 actual whole-organism physical ticks** (72+87+96+96; evaluation rollback), guard exit0 peak3,329.8 MiB. All 72 first positions eventful, and actual score vector, feature SHA, query SHA and committed first ID **exact identical across all caps** for every prompt. 

| Recovery cap (extra windows) | Prior-late 9: learned EOS / content+EOS exact | Prior-late physical ticks | Prior-success 9: exact | Control physical ticks | Total physical ticks |
|---|---|---:|---:|---:|---:|
|0|0 / 0|36|3|36|72|
|1 (prior)|0 / 0|45|9|42|87|
|2|**9 / 4**|54|9|42|96|
|4|9 / 4|54|9|42|96|

All nine prior late failures have **zero actual zonal spikes and zero Mesh winners at ticks4 and5** after committed content (tick3). Cap2 allows third actual position1 window tick6, all9 native eventful (723–1505 zonal spikes, 881–999 Mesh winners), all9 native chosen learned EOS (not forced), all four previously correct first tokens now content+EOS exact. Five remain wrong content despite successful termination. Six of nine controls required one extra window; all nine controls remain exact at cap2 with no extra cost beyond cap1 (same42 ticks). Cap2 vs cap4: **18/18 exact same observations, returned physical window frames, committed IDs, finish, ticks, and valid snapshot budget**. Extra capacity beyond2 is not used in this panel. At cap2 only one extra real tick per previously stalled case vs cap1, nine overall/87=10.34% incremental physical cost. No new failure in controls. Genuine causal dissociation: event opportunity controls one termination component, while first-token error persists and is not repaired by waiting.

This is strong evidence for the existing adaptive continuation policy in the measured selected cases, not a universal cap recommendation or release gate. All cases from one seed selected using known prior failure; prospective distinct prompts/seeds, full vocabulary and physical cost required. [Knowing When to Stop (2024)](https://arxiv.org/abs/2305.11322) provides a delay-adaptive SNN reliability framework for calibrated classifiers, not a transferable sequence-generation guarantee. [Dynamic Confidence ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_Unleashing_the_Potential_of_Spiking_Neural_Networks_with_Dynamic_Confidence_ICCV_2023_paper.pdf) motivates separate latency/accuracy curves. Here source uses event absence, not calibrated confidence; future fixed heldout cap and abstention policy with cost and stable score margins should not pretend to calibrate EOS correctness from these selected cases.

[Actual probe](native_late_event_recovery.py), [raw receipts](seed131.jsonl.gz), [independent summary](summary.json), [analyzer](analyze.py), [guard](seed131.stderr). From pinned source via PYTHONPATH and ledger root:
```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python ask-to-test/baseline/linux_guard.py python ask-to-test/late-event-recovery/native_late_event_recovery.py \
  --assets "$PUBLIC_BPE" --seed 131 \
  --reference ask-to-test/factorial-roles/consistent-seed131.jsonl.gz \
  --novelty ask-to-test/novelty-factor/seed131.jsonl.gz
```
