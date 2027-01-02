# G141 — equal-memory query-conditioned local metric: numerical context utility, no strong-base win

12 preregistered real WISDM device transfer panels, six fresh splits of same observed corpus, actor-disjoint FIT/SEL/CAL/HELD within panel. D=12, all three full models 156 binary64 coefficients=1248 B + same 384 B normalization. Conditional p(x)=softplus(a+B tanh(x[:D−1])) positive, signed diagonal interaction; competitive full directed and full contrastive affine Euclidean (same coefficient count). One focused analytic gradient and exact score/role test passed. Independent SEL chooses regularization, fixed cap128 all arms. Frozen context and shuffled context reuse identical conditional model and same real bilinear query, replace only its metric's context; actual observed held targets unchanged, not native causal intervention.

| held scope | full directed MRR/top1 | full affine MRR/top1 | conditional MRR/top1 | conditional frozen | conditional shifted context | equal-dose target sham |
|---|---:|---:|---:|---:|---:|---:|
| known |.52478/509|.52031/503|.48700/441|.47188/406|.45222/373|.29363/168|
| unseen |.63628/313|.63069/309|.62020/300|.61255/282|.59948/278|.43869/149|
| mixed (2320 queries) |.41273/518|.41284/527|.38968/472|.37820/433|.36441/409|.22250/165|

MRR actor-balanced. Mixed conditional beats frozen 9/12 (mean+.0115) and shifted context11/12 (+.0253), mean p per-axis held std1.684; known uplift+.0151/+.0348, unseen+.0076/+.0207, isolates measurable **numerical** context effect conditioned on own learned model. But only1/12 mixed wins against full directed (.38968 vs .41273), full affine matched .41284, so no geometry superiority or promotion. At equal 128 maximum iterations, chosen converged models only full directed4/12, full affine2/12, conditional3/12; SEL family refuses six entire panels (cannot compare subset aggregate to full baseline). This is a material optimization barrier. Median full directed/affine/conditional fit3365/1716/1581ms in shared run, not paired system latency.

Mixed calibration group coverage absolute rank39/132,43/132,39/132 and normalized gap109/132,108/132,99/132 respectively, no reliable domain transfer. G142 independently predeclared convex partition-of-unity metric with common 256 step cap to avoid nonlinear convergence as an alternative, not a held-tuned G141 correction. No HKB truth, graph, native or default change.
