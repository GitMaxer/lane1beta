# Round 07 — public language admission and matched-prefix observation

Exact source `97aa3a3aab1ff2b5baf0ecd2a70e4e447c758b38`, disposable CPU synthetic tiny vocabulary, PyTorch 2.6.0. No G3, GPU, official trainer, learned checkpoint, new learning rule, shared-input changes, masks or gold cues in free generation. Evidence ranks use `2E+2I−C−2R` (0–5 per dimension).

## A. Invalid decoding budget must not commit an online teaching operation — score 15

E5 I4 C1 R1. Public `pure_neural_generate_response` authorizes explicit online imprint (if already configured) before the decoder transaction begins, by design. Before this patch, `max_tokens` was only converted to `int()` after the teaching operation, inside beam search. A malformed NaN budget therefore triggers a real successful teaching pair, then raises a decode error. Other malformed values were silently coerced: boolean, fractional float, negative or numeric text; infinity/None fail only later. This is parameter admission, not a change to the intentional independent transaction for *valid* decode requests.

Actual baseline public call `Remember that neurons integrate sensory signals basal dendrites` with enabled external imprint and NaN budget on a disposable two-zone CPU population owner:

- Before: runtime SHA `c5db1cc7a82045ae44801987208a1cca3d87eed89c155d775422eb1ad20712c7`, tick 0.
- It raises `ValueError: cannot convert float NaN to integer` only after 1 actual training pair, 12 trained tokens, tick 30.
- After: runtime SHA `4ceca9142251b958fc4a77c959ab27d4857f1fd3165cb1a3d0ef321572bc7523`.

Fix: require a nonnegative integer (not bool) at the public generation boundary, before explicit imprint. Existing valid zero-budget semantics intentionally retained. Rejected requests leave exact whole-state digest and physical clock unchanged. Tests use actual public owner, not mocked training. User-authorized positive-budget explicit learning remains unchanged.

## B. Teacher-forced content must not contain EOS — score 13

E4 I3 C1 R0. Standalone `teacher_forced_likelihood` measures content rows and then a separate EOS termination row, but formerly accepted EOS embedded in or appended to the content reference, thereby scoring fictitious post-EOS continuation or duplicate terminal positions. The checked native capture wrapper and training already reject EOS-as-content; align the exposed evaluator with that boundary. Actual tiny native Coincidence fixture with explicit special-ID test codec exercises two malformed references. Its tokenizer is intentionally synthetic: this is **not** evidence that the production GPT-2 BPE recognizes a literal special-token string. Reject only encoded EOS, not text containing its printed representation. Preflight occurs inside existing evaluation transaction to protect BPE state. Rejected requests execute zero physical ticks (observer wraps the genuine `IntegratedOrganism.tick` preserving its signature). Normal content executes exactly one additional termination observation and restores anchor SHA.

## C. Matched-prefix TF/free observation — score 14, diagnostic only

E4 I4 C2 R0. Historical TF policy and free generation differ in fast ALIF release, FO boundary feedback, SON observe/reset, and role/filler context. Existing native replay protocol correctly discloses this. Do not silently redefine it or claim production-equivalence from teacher forcing.

A genuine 3×128 native CPU fixture with fixed controlled cortical weights (`seed19, c_m=.1, FF=2, dwell3`) first runs unconstrained one-beam free generation, no target. Native IDs `[0,0,0,22]` selected, `token_budget`. Only then reconstruct a separate synthetic test-codec reference `[0,0,0]` from the observed prefix, check exact re-tokenization, and run standalone TF on the restored exact anchor. All four positions (including termination) have identical prefixes, onset flags, tick IDs, eventful physical receipts, 516D features and full 32-token logits when `release_adaptation=False` for this particular unpunctuated control. Actual 14 physical ticks per arm. Terminal EOS rank18, probability .030665, margin −.192005, not correct. This positive parity result is conditional, not a language-quality or general protocol claim. Existing `test_native_generation_protocol_seam` independently demonstrates release-dependent failure under deliberately elevated fast adaptation. A raw string in this tiny vocabulary can omit unknown-display tokens; ID comparisons are authoritative here, not text quality.

The diagnostic uses baseline and candidate code on the same owner in the same process, replacing **only** the two changed method definitions using the exact base source. This separates genuine raw-state parity from process-local metadata (independent fresh baseline/candidate owners yielded identical input anchor, rollback, physical/feature/logit and output receipts but differed in post-generation state SHA). This distinction is recorded rather than dropping fields from the whole-state digest. `git diff` verifies only these two productions methods change. No runtime serializer or hash definition modified.

## Reproduction

`PYTHONPATH=$PWD:$PWD/tests /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round07_language_protocol.py --baseline-flat /path/to/exact-97aa3a3/ziwago/organism/flat.py`.

Dedicated actual tests `tests/test_nightlab_07_language_admission.py`: candidate **8/8 pass**, exact detached baseline **8/8 fail**. Source code is not deployed; all operations isolated CPU only.

### Two native positive/negative controls, same physical fixture

Use a new synthetic owner (not a learned checkpoint) with all registered projector columns equal and nonzero; order the native registered vocabulary with the desired tie control first, so unmodified real native argmax and full-vocabulary selection determine the outcome. This is not a proposed intervention or a production learning/EOS suppression scheme.

1. EOS-first (ID31): free produces one actual eventful EOS, no surface tokens, `learned_eos`, 5 physical ticks. TF on content `What` still reports predicted EOS at content position and then correct EOS at forced termination, 8 ticks. The first matched distribution is bitwise identical. The forced termination is **unreachable under that free greedy trajectory**, even if its own likelihood is good. Do not equate termination accuracy with reachable completion. Anchor/restored SHA `719495ca5633c2d658996a211d4bb8279b1a60203b5da4366e816bbe2dd49895`; valid free post-state SHA `a4564342c9a6c5e23d5e8202753cb83867bb54abc2f1fb85eb2710ca590bde91`.
2. Punctuation-first (ID7): free selects `[7,7,7]` (token budget); synthetic codec explicitly represents matched punctuation text `. .` as `[7,7]`. Both arms execute 11 physical ticks, with identical prefixes. At position 0 identical. At positions 1 and 2 actual native `fo.telemetry.boundary_markers` increments once in free and zero in TF, and the pre-step `fo._boundary_pending` is true in free, false in TF. Physical SHA differs at both positions, feature L2 `6.43755e−7`, then `.055064`; full-vocab logit L2 `0`, then `.028039`. Thus production-only feedback creates a concrete divergence even with the same prefix and continuous adaptation (`release_adaptation=False`). Identical tied columns keep argmax stable, deliberately isolating physiology rather than token choice. Anchor/restored SHA `ef04a24b4fe8035dc113cea03c1e2cd62ddffad8869b04812d732a83fd7e7e27`; free post-state SHA `5e097759cdf9c37ddc78abd157b2dd721925cb67f66a0414d3beec291f4dbe6c`.

All recorded ordinary and synthetic control states, scores, observed raw IDs, physical receipts, decisions and exact rollback hashes matched candidate/base method definitions on the same owner. Ordinary anchor/restored SHA `43e63b43ca52ba3125faf66fdaadb3a771bce6590d5d4f9a9a8c2fe5b77768d9` and free post-state SHA `76081ff1c9a4dce33537e498c08e73afbd71a63ea03c9c0d0335a2ede9d529b4`. Total 42+13+22 = 77 physical ticks per version, all reverted. Actual same-owner report ([raw JSON](round-07-language-protocol.json)), SHA256 `22f78ca909831f68df427a8a83b6277ea264eeefb7aabb6b2d81ecf466f73dcd`.

For subsequent trainer diagnostics, treat protocol id + FO commit semantics + actual prefix reachability as distinct evidence. A native production-aligned teacher-forced protocol would need to explicitly simulate commit/stop semantics, evaluate legal continuations and prove exact state recovery, not add the reference inside free generation. No such protocol or production path change is included here.
