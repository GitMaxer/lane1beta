# CA3 Fix #44 — bounded content residual compensation
[Fixed preregistration](../../residual-credit-preregistration.md), [native receipt-bound hook](../../credit_gain.py), [analysis](../../gain_analysis.py). Same runtime a352312e and prior branch 092c77f6. Three actual CPU native A360→B120/240/360 arms, same seed1877 short balanced panel, same observed A train-only span residual with E/T/Mesh/router write inhibition and redundant correct STOP W gate. Compare no gain compensation, bounded norm ratio (r^-1), bounded same-read compensation (r^-2), r = norm(projected residual) / norm(original native read), max factor4 for genuinely bound eventful B content only. Native CE and upstream learning path unchanged within each actual receipt; altered W may change subsequent trajectories. EOS only unchanged gain unless already-correct redundant STOP, no inference mask; no main/default change. The same-read projection's ideal original-feature dot product scales as r²; the capped r^-2 arm compensates this loss, not an unrestricted gain.

## Results
All three guards exit0, peak RSS 748–759 MiB. All 32 initial/preB native rows exact against prior, genuine A8/8 (4 newly acquired lexical heldout); control repeats all **80/80** prior complete STOP-gate native rows, all training W/bank/credit/physical exact. All 15 free-panel group owner restores pass. **240 actual free rows, 2,092 physical eval ticks, 2,160 native training ticks, 393 genuine updated positions.** CPU only.

| B dose | Control A / B | r^-1 A / B | r^-2 A / B | r^-2 A/B lexical heldout (/4 each) |
|---|---:|---:|---:|---:|
|120|8/8 / 0/8|8/8 / 0/8|8/8 / 0/8|4/0|
|240|8/8 / 0/8|8/8 / 0/8|**7/8 / 2/8**|3/2|
|360|6/8 / 0/8|6/8 / 0/8|**5/8 / 4/8**|2/3|

Both weaker arms fail B acquisition. In r^-2 at B240, both heldout blue prompts produce native blue+learned EOS, despite both train blue prompts still incorrect; all 16 cases eventful, one old tan heldout is misclassified as blue. B360: blue and pink lexical heldout acquisition (3/4) plus one train blue, one other blue train repeats blue without EOS (not exact). For old A, 7/8 eventful in r^-2 vs 6/8 in both weaker arms; two available old tan heldout intrusions select B tokens, one silent old red train. All available old A correct in weaker arms. Overall first availability at B360 10/16 control, 9/16 r^-1, 13/16 r^-2; not a controlled causal claim about availability. No arm passes joint full retention/new-acquisition gate. First B exact progress in this fixed native solution series, not generalization beyond this single synthetic owner.

| B dose wave | B native content mean target margin control / r^-1 / r^-2 | same-read post-update target rank1 control / r^-1 / r^-2 | r^-2 actual mean factor |
|---|---|---|---:|
|1|−8.86 / −8.34 / −7.70|0/10 / 0/10 / 0/10|3.770|
|2|−6.07 / −4.18 / −2.05|0/12 / 0/12 / 2/12|3.009|
|3|−5.05 / −2.90 / −0.89|0/12 / 1/12 / 6/12|3.388|

For all 186 genuine B updated positions, actual prior receipt bound and eventful, pre-learn W calculation matches raw native score exactly; logged compensation matches the projector wrapper's original/residual norm ratio (within 1e-6), actual rounded W delta matches actual projector receipt. All 34 content updates per arm; r^-2 cap hit 11 times. All EOS gain factors remain1; r^-2 B360 three no-longer-correct EOS positions receive real W correction, while four correct EOS writes are skipped (control/norm skip all seven). Thus stronger content can compete with EOS too, not pure efficacy with all termination intact. Same-read post is detached algebra on the same features after actual native W update; **not** a physical free prediction. Physical free acquisition validated separately as above.

Total actual W delta norm sums over B: 7.30 control, 13.66 r^-1, 24.30 r^-2. Protected A train-span full-vocab score L2 drift at B360 stays ~9.83e−6 / 9.73e−6 / 1.03e−5; E/T/Mesh/router hashes exact across each B wave. This near-exact invariant does *not* guarantee preservation on new native read trajectories. Credit gain can make new content competitive without directly changing protected old scores, but later live heldout drift permits old-A→new-B intrusions. Keep separate physiology/availability and read-space stabilization tests. Next: prospectively validate on fresh A-acquired owner; evaluate old-read residual vulnerability and conservative B content credit allocation/termination rather than selecting a dose after seeing heldouts.

[Full summary](gain-summary.json); raw gzip native, credit, projector, trace and guard receipts per arm included. SHA256SUMS covers result files. Reproduce in a separate directory with extracted native prior control baseline from nested-stop-credit, same Python/Torch CPU and asset digests listed in prior results:
```sh
PYTHONPATH=<checkout> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python linux_guard_900.py python -u credit_gain.py control seed1877-gain-control-credit.jsonl candidate_nested.py seed1877-gain-control-projector.jsonl experiment_order.py seed1877-gain-control-trace.jsonl driver_nested.py --assets <assets> --seed 1877 --panel short --order balanced_colors > seed1877-gain-control-native.jsonl 2> seed1877-gain-control.guard
# norm-comp and same-read-comp use corresponding prefixes.
python gain_analysis.py <results-dir> <prior-no-redundant-stop-native.jsonl>
```
