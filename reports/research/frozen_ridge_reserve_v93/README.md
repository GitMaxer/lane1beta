# V.93: independent actual native BPE frozen shrinkage reserve

V86 found small panel completion improvement 1/8→3/8 with teacher-calibrated regularization but no both-order pair solved. Test two predeclared frozen ridge values10 (GCV selection in both V86 owners) and .1 (one family-CV selection, unweighted here to test shrinkage alone) vs native .001 on new authored material prompt templates (3 train and2 holdout matched same-BPE-bag families per stage), fresh full native owners1889/1901. Primary GCV source in V86; no fit on test or hyperparameter search. Actual teacher capture and native proposal used, all287 registered columns compete, no decoder/score/label intervention.

Both owners admit actual prefill training; 36 actual teacher rows,168 physical acquisition ticks. Compare independent actual native free:
| Arm | Exact /8 | First correct /8 | EOS /8 | Both-order pairs /4 | Free physical clocks |
|---|---:|---:|---:|---:|---:|
| Native ridge .001 |1|4|5|0|94|
| Frozen ridge10 |0|2|8|0|49|
| Frozen ridge .1 |0|2|8|0|52|

24 actual free rollouts,195 whole physical clocks. V86 apparent improvement from strong shrinkage **fails independent new prompt families**; earlier EOS is not success/speed. No evidence of universal strong ridge or fixed EOS weighting. Preserve native baseline/default; further train-family robust calibration and actual causal prefix representations rather than promoting scalar lambda. Negative result valuable. No claims of G3/full language skill.

Reproduce: python tools/probes/deep_research_v_frozen_ridge_reserve.py --assets /tmp/lane-public-gpt2 --output-dir reports/research/frozen_ridge_reserve_v93.
