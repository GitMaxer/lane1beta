# CAM LXXIX: scaled native local representation trust cap

## Mechanism
Actual 4×256 native cortical fixture, top-k 2. Compare native, fixed half step, local relative trust cap and existing representation freeze under matched physical schedule and same restored old checkpoint. Not a new forward model. For both actual temporal and Mesh vector encoders use the native proposal U, computed from the true frame population/vector and credit tensors (plus native binding when present), divided by native temporal bins. Apply the native gain g multiplied by a scalar a. Trust a=min(1, tau*||W||_F/(g*||U||_F)) with tau=.00015 per event. Verify the actual rounded/clamped [-2,2] FP32 candidate satisfies ||W'-W||_F ≤ tau*||W||_F, with bounded backtracking. The bound is local to a single encoder event, not cumulative or a bound on changing features, routing, or future task score. The scope admits only live owner/native credited events and returns to normal native behavior outside the experiment.

Research: [STABLE](https://arxiv.org/abs/2611.10655) derives bounded margin erosion with a local score-stability condition for other classifiers; not an equivalence or a theorem for CAM. [Continual-learning rules shape representational drift](https://arxiv.org/abs/2608.16141) motivates differentiating representation stability from both acquisition and retention. [Dynamical isometry](https://proceedings.mlr.press/v306/rosseau26a.html) and [spectral collapse](https://proceedings.mlr.press/v306/prakash26b.html) motivate separate spectrum diagnostics, not calling a scalar cap a Jacobian-rank intervention. [Lyle et al.](https://proceedings.mlr.press/v274/lyle25a.html) find multiple independent plasticity-loss mechanisms. [Fast/slow successor features](https://proceedings.mlr.press/v306/chua26a.html) are a distinct multi-timescale control and not implemented here.

## Actual experiment
Fresh seeds 727,733,739; physical common old training 194 ticks, matched new 720 (180 per arm), actual evaluation 3,228 ticks plus 342 common baseline. Audit reconstructs 352 actual native encoder proposals and rounded writes from source arrays and native bindings, complete per-arm W hashes, physical tick receipts, and verifies freeze's exact zero encoder changes. Trust 115/116 proposals attenuated; max actual cap ratio .999999968. Native/half max ratio 12.3780/6.1785 (the cap is diagnostic only in those arms). Sum final per-seed Frobenius displacement is a descriptive aggregate, not a joined tensor norm.

| arm | native encoder writes | sum temporal delta | sum Mesh encoder delta | conditional old / new / fresh | eventful old / new / fresh | free correct old / new / fresh |
|---|---:|---:|---:|---|---|---|
| native |118|.109134|.165807|30/18/28|71/30/64|4/3/3|
| half |118|.054683|.083221|30/18/28|71/30/64|4/3/3|
| trust |116|.025415|.035042|25/16/24|66/28/60|4/3/3|
| freeze |0|0|0|25/16/24|66/28/60|4/3/3|

Conditional denominators 72/30/66, free cases 24/12/24 per arm, no both-correct free result. Half reduces final displacements approximately 49.9%/49.8% with same observed aggregate counts; not exact state or future equivalence. Strong trust reduces those displacements 76.7%/78.9% but matches freeze's lower observed conditional counts; all difference arises on seed727 (native/half have 10/6/9, trust/freeze 5/4/5). Eventful denominators also decline. This does not establish improved discrimination or generalized learning. Router actual weight changes zero, projector and Mesh synapses still trained.

Offline double-precision singular spectrum derived from the exact start and audited end *encoder parameter matrices* (not activation/NTK/Jacobian). Max absolute temporal stable-rank change native .014553, half .006861, trust .003755; Mesh .006730/.003306/.001439. Effective-energy-rank changes similarly small: native max .004731/.001994. The short fixture shows no substantial parameter spectrum collapse; not an argument against long-run plasticity loss, nor evidence of causal spectral preservation. Complete per-seed raw spectral diagnostics in audit.

Keep strict trust and freeze off. Modest half-gain is a new bounded candidate for independent longer evaluation, not adoption based on equal aggregate counts. No G3 or CUDA test.

Source pin 0e546e01252070cc6c1f3a23c2930d9fe624b9a2f80556a7c3e697993d073299; [raw gzip JSON](cam_phase79_native_representation_trust_2026-12-28.json.gz) SHA 56f571773e2cb0c0843ed6a9cafe142fa013532013ae4d6227293f3e56c3893c; [independent audit](cam_phase79_native_representation_trust_audit_2026-12-28.json) SHA a6f8573afc46a7ad8f4d987aaeb6ed2367d09453c5c7c5e25b93c7decd32a91c.

G3_tested=false; release_permitted=false.

## Local gates
Focused 1 passed. Full CPU contract selection plus CAM tests: 3,414 passed, 8 skipped, 15 subtests (430.74 s). Separate NightLab/native generation selection: 1,007 passed (101.74 s). Not additive.
