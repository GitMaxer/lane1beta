# V.86: actual native BPE teacher-family selection of ridge and position weights

Primary source: [Golub, Heath, Wahba: Generalized Cross-Validation as a Method for Choosing a Good Ridge Parameter](https://www.stat.yale.edu/~jtc5/312_612/readings/generalized-cross-validation-and-ridge_Golub-Heath-Wahba_79.pdf), Technometrics 1979. Research-only training objective, not decoder score intervention.

V61 RLS recovered near-exact native ridge but failed semantic sequence. Test whether native fixed lambda.001 overfits small actual native teacher panels. Actual public BPE material task, two fresh owner seeds1801/1811 and known templates (new owner not novel semantic distribution); actual matched pair families separated train/heldout. Capture training only, no duplicate prefill bypass. All registered287 output columns compete. Compare stock local ridge, analytic GCV over six predefined lambdas using teacher-only linear hat trace, and leave-training-family-out grid six lambdas×four first/second/EOS row-weight patterns, normalized weights for training objective. CV selects macro teacher position accuracy, then first-position accuracy and training validation MSE; never heldout free labels. Actual native owner restored before each candidate weight installation and independent free rollout. Dual solve in FP64 for n≪d, centered onehot. No inferred missing teacher rows.

Two completed owners,36 actual eventful teacher rows,168 physical acquisition ticks, no duplicate refusal. GCV chose lambda10 for both (effective df2.54/2.63), family position grid chose lambda.1 weights[1,1,.25] on seed1801 and lambda.01 weights[.5,1,2] on1811. Thus no consistent EOS weighting. Dual baseline max FP32 discrepancy≤2.33e-10.

| Arm | Exact /8 | First correct /8 | Learned EOS /8 | Both order pairs /4 | Actual free physical clocks |
|---|---:|---:|---:|---:|---:|
| Native ridge .001 |1|4|8|0|91|
| GCV ridge |3|3|8|0|76|
| Family position validation |3|3|8|0|76|

24 actual independent heldout free rollouts,243 free clocks. Small positive completion signal (new owner1811: 0→2), but first-token accuracy decreases and no both-order pair solved. GCV and weighted CV tie in aggregate; no evidence that specific position weighting improves over simple shrinkage. Different learned EOS timing is not hardware speed improvement. Stronger independent reserve with disjoint prompt families and fixed shrinkage needed; no default release. Two focused tests test_research_ridge_validation.py passed. Reproduce: python tools/probes/deep_research_v_ridge_validation.py --assets /tmp/lane-public-gpt2 --output-dir reports/research/ridge_validation_v86.
