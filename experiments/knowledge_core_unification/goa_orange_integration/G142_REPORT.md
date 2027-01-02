# G142 — convex partition-of-unity local metric, fixed source context action

12 fresh real WISDM actor-disjoint panels, repeated public corpus. D12, each model exactly156 binary64 parameters=1248 B + same384 B normalization, maxiter256 all arms, independent SEL regularization. New p(x)=softmax([x_0..x_(D−2),0]) P, nonnegative P, signed diagonal bilinear w; convex actor-balanced rank loss with all coefficients linear in score and actual fixed source features. One focused gradient and exact per-query reduction to ordinary cross-diagonal score passed. Full directed, full contrastive affine, G141 nonlinear conditional and same-dose target sham. Fixed-uniform and within-actor shifted context interventions keep bilinear query/model same, only p(x) changes.

| held scope | full directed MRR/top1 | full affine MRR/top1 | nonlinear conditional | partition local | partition frozen | partition shifted context | partition sham |
|---|---:|---:|---:|---:|---:|---:|---:|
| known |.53330/515|.52703/508|.50080/456|.49883/456|.49564/445|.49829/451|.27593/154|
| unseen |.61742/295|.62624/309|.64030/330|.63891/325|.64182/330|.63915/325|.41931/135|
| mixed (2332) |.41240/508|.41261/515|.40521/493|.40175/490|.39977/484|.40054/485|.20894/160|

MRR actor-balanced. Partition improves unseen mean over full directed (9/12 wins) and full affine (6/12), but loses known and mixed; context-specific change within partition tiny (mean held penalty std .1801 vs nonlinear1.5091; mixed p(x) vs uniform+.00198 and shuffled+.00121). Unseen fixed-uniform .64182 actually stronger. No evidence of substantive contextual cognition gain. All partition12/12 converged vs full directed8/12/full affine6/12/nonlinear7/12; median partition fit646.86ms vs2504.59/1258.28/1611.74 on shared hardware, real numerical convergence/latency useful. Independently SEL selected all12 (4 partition,4 affine,2 conditional,2 directed); mixed .40788/498 below fixed strong affine/direct, no selection uplift. No default. 

Mixed CAL group coverage rank39/132 and normalized gap106/132 for partition, mean sets11.668/16.523, not transferred coverage guarantee. The metric is a mathematically well-defined local convex query-conditioned penalty but strong global bases remain preferred on these data. Next investigate safe partial-query uncertainty for partition as an optional numerical reading method, not promotion of geometry. No HKB write, native or graph claim.
