# Round 15 — frozen native content/EOS geometry and unit-column limits

Base `4fb26f7c28603a8dcab3b4e4120e4d213ecb66be`. Offline diagnostic only; no production changes, live weight edits, slot install, inference masking, generation claims, official trainer, GPU/checkpoint or main/push.

## 1. Actual observations and identity

Re-observe R13 synthetic actual Flat CPU owners separately (3×128, 3 ticks/logical token, 32 registered token columns). Each has 4 train and 4 held-out families, 16 prompts, two positions per prompt (one content token and actual declared EOS). Each of four fillers is balanced per requested role in each split; no prompt, scene or unordered filler-pair family leakage. Plain native arm and causal prompt-role aligned arm follow identical canonical prefixes; optional role trace present only at onset. All 32 positions per arm/owner eventful. Strict physical destination verification, exact raw rollback after each observation. Native score is exact `decoder_input(feature) @ w_projector` in original dtype/order. No modified scores used in real organism.

The two recaptured anchors AND full labeled native observation data digests exactly match R13, not just approximate feature parity:

|Owner|Aggregate raw anchor/restored SHA-256|Native data SHA-256|Original projector SHA-256|
|---|---|---|---|
|19|`91cd1f6a921b610f0654b475e9b2774a399ff5f40ac51d3ba731dd11db70ef6b`|`9e7dc829ad8af8cee344e16508917f9a90ef2d385f3086ace21ad7d3d1f22407`|`5372ded9185b1b2a15f5711f6f1d051811442d49a76247f1842eeaf983f64077`|
|23|`2bd67133086b6b9b297a8b81e2e3ad48632f1c916a5b760437af750a98f859d1`|`7cde8bf3b3481c53ca3e34a371784e6263b89f59213decfaa94073591c7f01cf`|`5079f20da616eb00832d04203b3671564b88f0bcb43cb90768290ef16e5d018f`|

Original projector unchanged throughout; same-owner fit only. No cross-seed transfer. Stand-in synthetic grammar/token vocabulary is not BPE or G3.

## 2. Pairwise necessary margin ceiling (E5 I5 C1 R1 = 17)

For two different target columns a,b and signed observations zᵢ = +xᵢ if target a and −xᵢ if target b, any columns satisfying ||wₐ||,||wᵦ||≤c obey, for any nonnegative simplex α:

`min_i z_iᵀ(w_a−w_b) ≤ (Σ_i α_i z_i)ᵀ(w_a−w_b) ≤ 2c ||Σ_i α_i z_i||₂`.

Minimize the norm of the convex combination using the existing family hull solver; independently recompute the witness from original captured vectors and simplex coefficients. Numerical guard retained. Declared cap c=1.0002201 relaxes exact unit norm and closely covers the handoff's 2e−4 relative +2e−5 absolute tolerance; not an interval proof of FP32 norm implementation. Even scaling the bound to conservative c=1.001 leaves the important three ceilings below .1. Relaxed column-difference lower witness is **not** a simultaneous full-vocabulary candidate.

Each split has 16 reads, matrix rank 16 for both arms/owners. Rank alone misses the margin bottleneck:

|Owner|Arm|Split|Weakest content pair IDs|Pair interval lower–upper|Weakest true EOS-vs-content upper|
|---|---|---|---|---:|---:|
|19|plain|train|3/4|.543931–.543942|.969108|
|19|plain|dev|2/4|.507989–.507989|.989575|
|19|aligned|train|3/4|.194647–.194647|1.051443|
|19|aligned|dev|2/4|.082705–**.087268**|1.080908|
|23|plain|train|3/4|.472340–.472341|.997454|
|23|plain|dev|1/3|.463875–.463876|.957489|
|23|aligned|train|1/2|.091887–**.098425**|1.029985|
|23|aligned|dev|1/3|.058058–**.083178**|1.032786|

At declared common margin **.1**, aligned *held-out* content geometry is infeasible on both owners (and even aligned training geometry on seed23), before considering all the other vocabulary competitors or actual slot constraints. This is a fixed-read, normalized-column numerical necessity result; it is **not** a claim that top1 at zero margin or a future repr change is impossible. Plain bounds do not rule out .1, but do not prove simultaneous feasibility. The optional role gate replaces binding content with a query-only code and attenuates leading features; this measured contraction is consistent with loss of content discriminability, not proof of the ultimate causal bottleneck in G3. Held-out EOS contrasts have much larger pair ceilings, but that is not a stopping guarantee.

## 3. Lift pair simplex into joint full-vocabulary certificate (E5 I4 C1 R1 = 15)

Each explicit constraint j=(position i,target y,foil z) has linear matrix Aⱼ=xᵢ(e_y−e_z)ᵀ. A simplex λ gives aggregate G=Σλⱼ Aⱼ and common margin upper ≤cΣ_c ||G_c||₂. Relative to original W₀ and final delta radius R, alternative upper ≤〈G,W₀〉+R||G||_F. Use the tighter support, independently verify both from original data and rerun existing joint certificate with explicit witness.

A sparse two-target hull simplex can be placed exactly into the corresponding target–foil rows of the **full registered vocabulary** constraints (16×31=496 per split), zero elsewhere. Generic projected search (12 steps) was inconclusive in every tested slice. Lifting the strongest pair found a certified infeasibility where generic search missed:

|Owner/split (aligned)|Full 496 constraints, broad radius≈11.315 (covers all capped columns)|Full 496 constraints, radius1|Raw .1-gap (broad)|
|---|---:|---:|---:|
|19 dev|**.08726814**|.06156129|.01273222|
|23 dev|**.08317810**|.05770101|.01682227|
|23 train|**.09842545**|.06850188|.00157491|

All independently rechecked nonnegative simplex witnesses, numerical guards included. Broad radius includes every final matrix satisfying the column cap by triangle inequality. Radius1 is a declared hypothetical final intervention budget, not an accepted native trust region. Full constraint proof does not ban EOS or any other token, and the weaker content-pair subset is geometry-only. The lifted witness is a useful exact sparse initialization/search method for future constrained diagnostics; no lower/feasibility claim from an unsuccessful search.

## 4. Separate normalized materialization witness (E5 I3 C1 R1 = 13)

R13 unconstrained ridge demonstrated train fit but ignores native weight norm. Here fit ridge λ=.01 on **train only**, materialize only the four observed content columns, or all five observed content+EOS columns, in original FP32 and normalize them. Remaining 28/27 native columns are bitwise unchanged, including EOS in content-only arm. Existing projector tensor normalization/support validator passes (not full slot acceptance), maximum unit norm deviation <7e−7. Score every original registered column in the physical capture; no inference masks or post-score bonuses. Full captured score SHA and actual per-pair minimum margin checked against necessary pair ceiling. No candidate installed.

|Owner/arm|Train objective|Final Δ norm|Train content/EOS top1|Dev content/EOS top1|Dev content mean/min full-vocab margin|Dev content ≥.1|
|---|---|---:|---:|---:|---:|---:|
|19 plain|content only|2.883|8/0|3/0|−.160/−.612|1/8|
|19 plain|content+EOS|3.196|8/8|2/8|−.167/−.566|1/8|
|19 aligned|content only|2.836|8/0|1/0|−.065/−.158|0/8|
|19 aligned|content+EOS|3.118|7/8|1/8|−.072/−.158|0/8|
|23 plain|content only|2.797|8/0|2/0|−.130/−.554|1/8|
|23 plain|content+EOS|3.140|8/8|1/8|−.149/−.520|1/8|
|23 aligned|content only|2.835|5/0|0/0|−.103/−.167|0/8|
|23 aligned|content+EOS|3.179|3/8|0/8|−.106/−.198|0/8|

Each top1 count denominator 8. In aligned arm, comparing only four supervised content columns falsely looks stronger (train 8/8 for both, dev 2–3/8), while **full registered vocabulary** fails some even in train. EOS-inclusive arms all score true EOS 8/8 on held-out canonical one-token responses; EOS untrained gives 0/8. R13 role-position-only control also achieved EOS8/8: this is a one-token termination shortcut, not real free stopping. The actual native projector remained content and EOS 0/8 heldout in all arms. No artificial successful generation was attempted.

## 5. Research conclusion

Do not install these probes or scale normalized decoder-only tuning. The native role gate's optional query-code benefit from R13 unconstrained interpolation does **not** survive the native geometry constraint in this fixture; necessary fixed-read margin bound identifies a content separation problem before EOS. Future trainer should verify content-vs-content, content-vs-all registered competitors and true EOS separately; use bounded native response geometry and preserve content identity when adding semantic query signal. Re-test genuine variable-length family-held-out trajectories and all-zone corridors before even considering G3 intervention. No production policy recommendation beyond diagnostic priority, no cross-seed generalization/30B capability claim.

Artifacts: `round-15-speech-margin-seed19.json`, `round-15-speech-margin-seed23.json` contain complete metrics, physical data SHA, simplex coefficients, independent support checks, candidate and score digests. Reproduce independently with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD:$PWD/tests /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round15_speech_margin.py --seed 19` and `--seed 23`. No candidate tensor exported as knowledge slot.

Final dedicated tests **7/7**, including zero ceiling on identical contradictory reads, opposite-vector EOS contrast, exact pair→joint lift, independently checked joint conflict, malformed float labels refused (no silent token coercion), actual native capture/rollback and unchanged projector, and untouched-column materialization. Evidence SHA-256: seed19 `f5e0bf3a122a648ff57ea9452245124cae2bf8b92ed8a01f1e646b175c181b3f`, seed23 `e2641c5b83d97cda18baa9e6891496d637dc7b862ad26407e35b1fa6c3f5fd61`. Final label-admission strengthening rejects malformed inputs only; all recorded actual labels are exact integer IDs.
