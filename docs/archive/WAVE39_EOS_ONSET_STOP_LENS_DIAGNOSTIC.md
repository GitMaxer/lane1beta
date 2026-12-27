# Wave39 — isolate content failure, stopping feasibility and protected fixed-readout margins

Base b61426432de6c59a54c5c2c787018db81c063d2b. Isolated scientific probe only. No official trainer/training code, native learning/inference, G3/GPU, checkpoint, in-flight Wave27 or slot release changed.

## Motivation and evidence boundary

Wave27 summary supplied for this research: historical 15/16, roles 17/24, recombination 2/8, all dev outcomes 0, and 24 matched onset observations against 0 matched stop observations. These reported denominators motivate a separate stopping-coverage and content-separability diagnosis; this Wave39 tool was not given the raw G3 feature tensors or receipts from that run, so no numerical G3 lens result or independent reproduction is claimed. Historical fitted correctness does not demonstrate heldout semantic composition. Zero observed stops is not evidence that EOS weights are wrong or that they can be corrected; it is missing required coverage.

A fixed representation may fail even when EOS is not the top competitor: if the best independently accepted continuation token is not better than other content, changing EOS alone cannot produce a positive correct-content margin. Conversely, if content already ranks correctly among non-EOS, a stop/continue separation problem might be localized to a single EOS column. These cases should be distinguished before optimizing or spending scarce native capture budget. Native trajectories, full free outputs, retention and assimilation remain independent gates.

Related primary work Murray & Chiang, *Correcting Length Bias in Neural Machine Translation* (2018), https://aclanthology.org/W18-6322/ discusses a different autoregressive setting and brevity bias. We do not import a length reward or EOS suppression into the organism; this is a measured fixed-readout diagnosis only.

## EOS-only ideal lens

For actual fixed post-axis read x_i and existing projector W, freeze every content column. Compute all-vocabulary non-EOS maxima in bounded FP64 chunks. Independently adjudicated STOP and CONTINUE positions are distinct; if EOS and continuation are both acceptable at the exact prefix, label UNKNOWN. No event is not a probability row and cannot qualify. Duplicate prefix identities reject; caller supplies exact anchor/capture/protocol identity. The real adapter below reads existing native receipts; direct array mode is caller-attested, not independent provenance proof.

For stop row i, t_i=max_{j≠EOS} x_iᵀ w_j, require x_iᵀw_e−t_i≥m_i.
For definite continuation, t_i=max_{a∈A_i} x_iᵀw_a among all independently accepted NEXT content columns; require t_i−x_iᵀw_e≥m_i. Also check separate immutable non-EOS margin t_i−max_{j∉A_i,j≠EOS} x_iᵀw_j≥m_i. If no wrong content competitor exists, there is no content-only obstruction. If this margin is definitely below its required value, report a fixed-content blocker independent of any EOS intervention. Near numerical boundaries remain inconclusive.

Protect old rows only when the baseline already has an eventful, numerically positive full target margin (for continuation, minimum of content-only and EOS margins; for stop, EOS-vs-all-content). Otherwise report unproven protected baseline rather than crediting 0→0. For proved rows use max(requested margin, old baseline margin−declared allowable drop). This is only a fixed-readout protected-margin proxy, NOT live retention.

Let A_i=+x_i for stop, −x_i for continue; b_i=+t_i+m_i or −t_i+m_i respectively. Let w_0 be the original EOS column and C={w: ||w||≤R, ||w−w_0||≤d}, with w_0 inside the declared ideal cap. The maximum worst residual is

γ* = max_{w∈C} min_i(A_iᵀw−b_i).

For any feasible primal point w, its minimum residual lower-bounds γ*. For any simplex λ≥0, sum λ=1, g=Aᵀλ,

γ* ≤ h_C(g)−λᵀb.

Existing joint margin diagnostics apply individual-ball support bounds; this probe supplies a tighter **intersection lens** bound. When neither individual-ball maximizing point is in the other ball, both surfaces are active. With a=||w_0||, u=w_0/a, ℓ=(R²+a²−d²)/(2a), the intersection plane is uᵀw=ℓ and transverse radius sqrt(R²−ℓ²). Optimize in the transverse direction g−(gᵀu)u. Handle zero/degenerate/near-tangent cases conservatively.

Crucially, the numerical upper does not depend on exact primal support geometry: every vector q gives the independently valid support upper

h_C(g) ≤ R||g−q||+qᵀw_0+d||q||.

Approximate KKT normals at the lens point propose a split q; compare to the always-valid q=0 and q=g. This bound is tighter when the individually best cap and trust points conflict; even a numerically imperfect q remains a valid decomposition in exact arithmetic. Check the primal point inside both balls, backing toward a known feasible interior point when necessary. Use bounded projected-subgradient simplex search, retaining best feasible lower and split-support upper. Search is heuristic; the returned materialized witness and independently evaluated support bounds, not iteration convergence, carry the numerical evidence. Include scaled arithmetic guards for computed scores, thresholds and support, but not interval arithmetic. A negative upper rules out this particular fixed EOS-only margin problem; a nonnegative lower gives a numerical fixed-feature witness, not a native-trained candidate. Cap and radius are final ideal column constraints, no retraction claim.

Analytic synthetic control: R=d=1, w_0=(1,0), g=(0,1), individual bounds both 1, exact lens support sqrt(3)/2 at (1/2,sqrt(3)/2). Thus a stop margin .9 can be ruled out even though separate ball supports cannot. Forty randomized 2D brute sampled boundary comparisons check split upper and feasible point. Tests also distinguish immutable content failure, actual missing stop/continue coverage, ambiguous semantics, unproven protection and borderline numerical abstention.

Primary mathematical basis: Sion, *On general minimax theorems* (1958), https://msp.org/pjm/1958/8-1/pjm-v8-n1-p14-p.pdf ; Boyd & Vandenberghe, *Convex Optimization*, https://web.stanford.edu/~boyd/cvxbook/ . The support splitting inequality follows directly from Cauchy-Schwarz on the two balls; no claim that these references prescribe a Lane1 trainer or prove convergence of this numerical search.

## Read-only native evidence adapter

`diagnose_native_eos_lens` accepts existing native teacher-forced F0 capture receipts. It pins exact source/cases/batch/protocol, structural destination support, source restored and no learning; verifies exact anchor before/after, tokenizes independent complete alternatives under read-only context and validates canonical content/EOS targets, event flags, physical tick chronology and per-case denominators. Uses separately captured actual native post-role decoder-axis/dtype inputs, not reconstructed role vectors. Acceptable alternative NEXT tokens are determined from independently adjudicated complete answer sets conditional on the actual observed canonical prefix. No alternative later physiological rows are synthesized, no free-generation parity asserted. FP64 full-vocabulary scores are mathematical geometry, not a bitwise native raw-score parity claim.

Actual tiny CPU control: two complete cases, structurally checked native F0 capture, 12 physical ticks. 2 eventful STOP positions, 0 eventful onset/continue positions. Thus the probe correctly returns INSUFFICIENT_OBSERVED_STOP_OR_CONTINUE and no lens solve. The original source SHA is exact, adapter executes zero physical ticks. This is the reverse missing-coverage pattern of the supplied Wave27 summary and reinforces why neither phase is optional. No positive native language claim.

## Proposed next scientific sequence (not executed)

1. Same exact organism/anchor, independent semantic family splits, identical protocol and true native prefix receipts. Count attempted/observed eventful onset, intermediate continuation, and terminal stop separately; report missing and ambiguous labels. Do not interpret 0 matched stops as 0/24 stop classification performance unless those are truly measured stop opportunities.
2. On eventful onset rows, measure acceptable-content-vs-content rank and margin across all native columns. If content blockers remain, EOS-only changes cannot repair them. Pair role swaps and recombinations by independent families before drawing representation conclusions.
3. Only when both stop and continue are genuinely observed, evaluate the lens with a predeclared small final-delta budget and source cap. Include independently verified old-case protected rows. If no feasible numerical lens witness, distinguish fixed-content obstruction, EOS-only obstruction and unresolved numerical bounds. Do not submit a diagnostic column witness to native install.
4. Any candidate proposed separately by the trainer developer must still pass actual same-anchor no-op vs intervention, free rollout, all-zone corridors through warmup, independently positive old-knowledge retention and subsequent live-learning tests. Compare source/state/protocol identities, event coverage and physical cost. Neither matched teacher-forced features nor ideal margin witnesses establish x=0 or native transfer.

## Verification

9/9 focused CPU PASS (25.23 seconds): analytic lens and 40 sampled random geometric controls, fixed-content blocker, protected-baseline and numerical-boundary cases, unknown/no-event abstention, and real tiny native captured EOS geometry adapter. No official trainer source modified. No GPU, G3, native release or language-generation success claim.
