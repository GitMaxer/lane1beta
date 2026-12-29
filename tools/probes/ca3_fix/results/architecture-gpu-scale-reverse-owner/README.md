# Stage60 — reverse GPU-acquired same-owner crossover and round-trip

Complete independent actual native GPU acquisition at8×512 (4096 neurons), fixed seed1979, same initial W/CA3/clock/cases/schedule and runtime as Stage54, verified official free Tesla T4. Actual 360 train ticks with 72 updates (24 each wave), measured salience allocation boundary corrected on GPU as before. Train W hashes differ from previous GPU acquisition on all3 waves, but dense/sparse/clock and update counts match all3. Native GPU-acquired decisions reproduce prior Stage54 16/16 despite raw feature hashes differing32/32.

| Physical inference from one GPU-acquired owner | Available | Exact target+EOS | Same decision/rank/time sequence vs acquired GPU |
|---|---:|---:|---:|
| actual CUDA acquired |16/16|10/16|16/16|
| actual CPU moved |16/16|10/16|16/16|
| actual CUDA return |16/16|10/16|16/16|

Both device moves exact W/dense/sparse/clock, actual pyr placement confirmed CPU/CUDA, full panels same-owner rollback exact. CPU read feature hashes differ32/32, max actual target margin delta .01914024; return CUDA hashes still differ32/32 but margin delta at most1.91e-6 and all decisions/rank/time exact. All four prior switched unseen-bowl role cases remain **David ID3271** when GPU-acquired owner moves to CPU and returns to GPU, unlike independent CPU acquisition's Mary ID5335. Combined with Stage59 (CPU acquired stays CPU choice upon CUDA move), this is a strong two-direction crossover localization of observed identity switch to acquisition/learned-state differences (or their interaction with native read), rather than inference hardware choice alone. It does not isolate a particular training update, and model behavior across build/host may differ. The shared relational collapse is not solved by either hardware.

Actual 48 complete native free / 444 eval / 360 train ticks / 72 updates, zero partial failures, official free runtime deleted active0. Guard exit0 wall352.508s RSS2437.05MiB device peak642.36MiB; verified compressed receipts and sanitized report. No production/main modifications. Next useful question: native train first-divergent score/update or matched W/read state ablation; not more repeated small GPU portability runs.

### Detached joint-contrast audit (all prior actual panels, no extra native observations)

Individual10/16 exact hides **only2/8 jointly exact role pairs** (same event assignment, opposing giver/receiver questions) in every Stage40/51/54/59/60 complete panel: train pen active assignment0 and heldout pen passive assignment0. Heldout1/6 and new bowl0/4. Separately, hold the question role fixed and reverse the actual event actor assignment: CPU-acquired 8×512 owners both exact2/8 (heldout1/6), GPU-acquired 8×512 and small geometry both exact4/8 (heldout3/6). The latter succeeds for giver role0 across objects and paraphrases, but the opposing role remains collapsed; **neither geometry nor backend resolves role composition**. All paired first events are available. These are distinct contrast metrics, never substitute assignment consistency for role joint correctness. `pair_audit.py` and `pair-summary.json` reproduce all from actual native raw streams. This is a more informative cross-axis comparator to Stage56's heldout context-pair results (12/12 vs3/12 after causal access recovery).
