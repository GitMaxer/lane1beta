# Round 13 — prompt-role semantic alignment vs value-only readout

Base `24a8da7dc5c1f48e0d96cada9fd6a4a10f3091ee`. Research only: no production changes, no decoder or other slot installation, no external model/API, no live training, no GPU/checkpoint or main/push.

## Experiment and admission

Two independent synthetic actual Flat CPU owners (3 zones ×128 neurons, 3 ticks per token, 32 registered token columns), seed19 and seed23. Each independently fitted its own offline probe, **never** transferred weights between organisms. Stand-in codec is a defined 31-token synthetic grammar plus EOS; not native GPT-2 BPE or actual language knowledge.

16 prompts, 8 scene families; each scene supplies an agent and recipient query. Train scene0–3 use unordered filler pairs alpha/beta and gamma/delta in both orientations; held-out scene4–7 use alpha/gamma and beta/delta. No scene IDs, prompts or unordered pair families cross splits. Each requested role has each of the four fillers exactly once per split. Thus role alone does not disclose the next token. No target, answer or validation output determines the synthetic role code: `prompt_role(prompt)` reads the explicit question field, with fixed sparse 8×256 query-role vectors shared across every scene. The native role mechanism is an **externally supplied causal input in the experimental arm**, not proof that the organism infers roles itself.

Value-only arm observes normal native features. Semantic-aligned arm supplies requested-role vector only at onset to the existing native Coincidence role gate, then removes it; no invented per-zone afferents. Both use actual teacher-forced full windows with strict native structural destination verification. The physical receipt fields captured from every real frame are tick, active zones, final source, activity, afferents and spike rasters; feature and score copies are detached. Native decoder scores are verified exactly as `decoder_input(feature) @ w_projector` on eventful positions. The next-token label is independently attached **after** capture. There are 32 observed positions per arm/owner (16 content +16 EOS; all eventful). A same-owner exact rollback digest is checked after every native transaction including free decoding. No knowledge installation or adaptation.

## Offline fit — external diagnostic, not native column materialization

For one owner and arm, stack training native decoder inputs X (16×516, double), one-hot target Y (16×32), and solve
`W = Xᵀ (XXᵀ + 0.01 I)⁻¹ Y`.
Fixed ridge λ=.01, no bias, no held-out hyperparameter tuning. Compare full-vocabulary rank (ties native original column order), target minus best-other margin including EOS, and content/termination separately. Weights are unbounded offline ridge, not unit columns or admissible native slot; this is a feasibility instrument, not evidence that these weights can be installed. The train rank was 16 in all four fits, so interpolation is not strong evidence. Role-only control uses only two query-role indicators and position (onset/termination), and is fitted independently on the same training rows.

|Owner|Arm|Train content|Dev content|Dev content mean rank|Dev content mean margin|Dev EOS|W Frobenius norm|
|---|---|---:|---:|---:|---:|---:|---:|
|19|value-only|8/8|1/8|9.75|−.32537|8/8|4.0896|
|19|role-aligned|8/8|3/8|6.125|−.20455|8/8|10.1875|
|23|value-only|8/8|2/8|9.75|−.30715|8/8|4.5456|
|23|role-aligned|8/8|3/8|9.375|−.13763|8/8|10.1505|
|both (separate)|role-only control|—|2/8 each|2.5|approximately 0 (ties)|8/8 each|—|

Both trained arms fit EOS 8/8 in both train and dev, no premature EOS in held-out content. **But role-only/position control also gets 8/8 EOS** because the synthetic answer has exactly one token. This is a position shortcut, not learned stopping or evidence of useful generation. All native pre-existing projector held-out content and termination top1 were 0/8, both arms and both owners. Offline aligned arm gains 2 and 1 held-out correct cases relative to value-only but beats role-only by only one case; negative mean margin persists; role gate needs ~2.49× and ~2.23× external norm. Do not treat this as positive language feasibility or select an official trainer on such a tiny controlled result.

## Causal continuity, matched native traces

Within each owner's aligned/no-role pair, all 16 onset and all 16 continuation physical receipt field hashes match exactly. At onset the pre-role feature matches exactly (16/16). On continuation pre-role feature differs (16/16), even though no role is resupplied and physical receipts are unchanged. Median L2 effects:

|Owner|Position|Full feature|Logit|Field [0:64]|History [64:128]|Binding [128:384]|Population/rate|
|---|---|---:|---:|---:|---:|---:|---:|
|19|onset|1.66710|.40001|.75000|.75000|1.28616|0|
|19|continuation|.80151|.19246|0|.50299|.61768|0|
|23|onset|1.64526|.39295|.75000|.75000|1.25773|0|
|23|continuation|.82332|.20269|0|.50297|.65141|0|

This supports a narrow finding: optional input-role transformation affects current read and recurrent history/binding across the next logical position despite unchanged measured physical receipt fields. It is not evidence that Cortex learned semantic roles; it does not identify a causal effect outside these observed feature blocks.

Free generation checked on two held-out prompts per owner × both arms. Without any supplied answer, native generation selected wrong initial content in all 8 trials, finishing at its two-token budget (no useful response). At onset native free/TF corpus reference scores, feature and measured physical receipt fields match exactly. In separate rollback transactions, replay solely the **already observed native-selected first token** as teacher reference and compare only exact matching committed prefixes. At both positions all 16/16 matched native free-vs-replay features/logits/physical receipt hashes are exact (8 per owner), release adaptation false; these replay traces are excluded from offline fitting. This bounds the matched-prefix seam for these short nonpunctuated synthetic cases, not a proof of full TF/free equivalence or G3 behavior.

## Exact identity and reproducibility

|owner|aggregate raw anchor/restored SHA-256|native data SHA-256|
|---|---|---|
|19|`91cd1f6a921b610f0654b475e9b2774a399ff5f40ac51d3ba731dd11db70ef6b`|`9e7dc829ad8af8cee344e16508917f9a90ef2d385f3086ace21ad7d3d1f22407`|
|23|`2bd67133086b6b9b297a8b81e2e3ad48632f1c916a5b760437af750a98f859d1`|`7cde8bf3b3481c53ca3e34a371784e6263b89f59213decfaa94073591c7f01cf`|

Evidence `round-13-teacher-alignment-seed19.json`, `round-13-teacher-alignment-seed23.json` contains complete case receipts, physical/feature/logit observation digests, measured per-block effects, metrics, and free-prefix replay checks. Restore equality asserted after every capture. No weights saved or exported. Five dedicated tests pass: role/filler/pair split, native paired capture/continuity, native free-prefix replay, held-out-label change leaves training fit SHA identical, native tie/absence accounting.

Run `PYTHONPATH=$PWD:$PWD/tests /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round13_teacher_alignment.py --seed 19` and independently `--seed 23`; `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ... -m pytest -q tests/test_nightlab_13_teacher_alignment.py`.

## Research decision (E5 I3 C2 R1 = 12)

Keep as offline diagnostic. The same small positive role-alignment trend across two independently fitted owners is more informative than a single train success, but negative margins, norm inflation and EOS position shortcut are strong reasons not to scale or install. Next gate: larger family-disjoint balanced event corpus with variable-length content, ambiguous legal answers, explicit continuing/termination classes without positional shortcuts, matched causal role/answer perturbations and robust held-out content margins under native prefix drift. Compare teacher value-only soft distribution vs causal role-aware auxiliary objective using actual physical evidence, not merely a supplied oracle vector. Only then consider unit-column/corridor-constrained native intervention experiments. No broad capability claim.

Artifact content SHA-256: seed19 `623842dd1f93942182fb1e02454c282c1f0c6e9e1517c293a0c16f345b5df7c2`, seed23 `90f551af0ae768699b27a0339828a03309e5e5780314e09d0fe622bcd8b698a5`.
