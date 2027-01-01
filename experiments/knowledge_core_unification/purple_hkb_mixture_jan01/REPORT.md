# Wave5 — Independent mixture/context falsification (HKB 256/512D)

**Decision: strict proposal-only context veto passed this panel; NO-GO for extra mixture computation as an admission policy. No runtime promotion.** The independent direct-source comparator matched HKB, and the simpler pre-held context-only ablation made exactly the same decisions. This is a conservative safety trade-off, not an increase in knowledge or proof of biological inference.

## Design and source boundary

- Fresh synthetic worlds authored through actual `KnowledgeBody.write`, live Atlas witness groups, `joint.factual`, `Memory.acquire`, `SealedMemory`, full page unbinding and `BatchBank` current source guard (Wave4). Each world has its own identity labels, source groups, scope and two contexts. 54 qualified fields per world including forward/reverse roles, independently verified 2–4 groups. Partial sources have explicit sparse masks. Exact duplicate, near duplicate, conflict and wrong-role/context cases are preserved rather than merged. No Wave4 held instances or thresholds consulted.
- 4 training and 4 calibration worlds, 8 held worlds, width alternate per *distinct* world (four each at D256/D512 held), never replay one world at both widths. 146 cases/world; train584/cal584/held1168, 2336 total. The 146 cases in each world share source fields and are correlated. Independent statistical unit is the world, not a row or repeated query. Each held world contains 62 positive, 84 negative cases. Perturbed geometry is not natural-language paraphrase or proof of native Ziwago behavior.
- Full eligible pair enumeration, up to 64 fields. Scalar is exact current content-search metric. Pair mixture must fit on identical common facets (>=75% of cue, at least 3) and beat the globally strongest singleton after coverage penalty. Absolute gain `min(d_a,d_b)-d_mix`; relative gain divides by weaker denominator `min(d_a,d_b)`, bounded by 1. Coefficients .12–.88, minimum pair separation .002. Joint score requires consistent alpha across the two predetermined alternating facet subsets, both with at least two facets, both showing positive relative gain, and alpha difference <=.20. No measured probability or true independently sampled facets is implied. Cross-context gap is best rival context scalar score minus best query-context scalar score, so small/negative gap means refusal. An identical vector in another plausible context does not identify which origin was intended, absent trustworthy contextual provenance. Pair component hypotheses/witnesses retained separately, never create fact.
- Direct-source comparator independently enumerates every live raw Atlas incidence key, checks pins and indexed/exhaustive evidence frame parity, then directly scores jointly attested field geometry, including all same-scope/time rival-context fields. It is not HKB-decoded and cannot use query labels. Source-complete HKB verifies equality of recovered and raw-source field sets and geometry/proofs. All 2336 cases matched direct-source feature numeric scores within 1e-8, non-tied candidate identity, and current exact bounded scalar eligible count/top score. A coherently rehashed memory omission of duplicate slot is refused. No arbitrary rehashed memory certificate, no inference/fact conflation. Source support count is reported, not treated as cue confidence.
- Primary preregistration/code SHA manifest locked before collection. Training/calibration risk requirement zero wrong across every world, >=12 correct overall and >=1 each world per split. Maximize calibration coverage then train, fixed conservative tie. No feasible policy disabled. Primary policy lock `d1b0b35368be86e2b4a593453f07d2054a6c26247a496d8201fc84e0e80c186c`. Secondary ablation (context alone, absolute+context, relative+context, joint-only+context) preregistered and locked **after primary calibration, before any held generation**, lock `8f5777366b9fbd4c3e572ba9439df9010cf79d78a9881a3499f5fb5641aba720`. Held runner verifies code and train/cal hashes; no held retuning. Raw data and policy files retained.

## Locked results

| Method | Train correct / accepted | Calibration correct / accepted | Held correct / accepted | Held wrong | Positive held coverage |
|---|---:|---:|---:|---:|---:|
| Existing default scalar (no calibration; diagnostic) | — | — |480/920|440|96.77%|
| Calibrated scalar |disabled|disabled|0/0|0|0%|
| Calibrated abs pair residual |disabled|disabled|0/0|0|0%|
| Calibrated relative pair residual |disabled|disabled|0/0|0|0%|
| Relative + joint + context gap |61/61|59/59|118/118|0|23.79%|
| Strong direct-source flat joint+context |61/61|59/59|118/118|0|23.79%|
| Context gap alone, secondary |61/61|59/59|118/118|0|23.79%|
| Abs+context, relative+context, joint-only+context, secondary |61/61 each|59/59 each|118/118 each|0|23.79%|

**Zero selected-case differences across all five joint/context and flat/ablation controls on all 2336 cases.** Thus context gap plus stringent scalar/margin/coverage thresholds accounts for entire observed admission benefit. Relative and partitioned evidence adds no selective-coverage gain at the strict operating point. The original scalar had 47.83% empirical wrong proposals on the held panel; that is an intentionally adversarial distribution, not an expected deployment error rate. Calibrated scalar/abs/rel searched 288/2304/2304 policies, none met the zero criterion in train/cal. Joint+context searched 82,944, 7776 met the gate; selected `score<=.0008, margin>=.035, coverage=1, rel<=.05, joint<=.05, context_gap>=.02`. Context-only selected identical scalar/coverage/context conditions, no pair computation needed. Relative gains are useful uncertainty diagnostics, not the cause of safe admission here.

### Independent held world results

| World | Width | Default accepted/correct/wrong | Context-only + all equal variants correct/accepted/wrong |
|---|---:|---:|---:|
|57203|256|117/60/57|14/14/0|
|57221|512|114/60/54|14/14/0|
|57223|256|114/60/54|16/16/0|
|57241|512|115/60/55|14/14/0|
|57251|256|114/60/54|15/15/0|
|57259|512|111/60/51|17/17/0|
|57269|256|118/60/58|13/13/0|
|57271|512|117/60/57|15/15/0|

No false accept in any of 8 independent worlds. Even assuming independent identically sampled worlds, an exact one-sided 95% upper bound for **probability a new world has at least one error** after 0/8 is `1-.05^(1/8)=31.23%`. Not a guarantee of zero risk. Finite strict-zero panel only. 672/672 negatives refused, 378/496 valid cues also refused. No noisy positives and no near-duplicate positives admitted; only 2/112 sparse cue, 6/112 reverse, 78/112 clean perturbation, 32/32 sparse source accepted. A source may be sparsely stored but the actual cue fully covered by that source, explaining sparse-source contrast. Both 2-, 3- and 4-source-group fields occur; no arbitrary confidence score or authority escalation. Geometry can't resolve indistinguishable cues: abstention is intentional.

### Post-hoc diagnostic, no policy modification

Relative gain >.05 was present in 48/48 balanced mixed, 117/144 weak mixed, 189/192 sparse mixed, 0/112 clean-noise positives. Joint consistency >.05 in 48/48,117/144,187/192,0/112 respectively. Near-duplicate mixed16/16 did not cross .05 in either metric, owing to small factor separation. Therefore no universal mixture detector. Neither residual threshold could independently handle adversarial context overlaps or near-duplicate ambiguities. All 384 mixed cues refused by full gate, as were 96 context overlaps, 16 exact and16 near duplicates, 48 wrong-role,48 wrong-context,48 unknown,16 conflict. Numeric score alone is not semantic certainty. Future independent panel should examine improved positive coverage through verified contextual provenance (e.g. actual physical input/source registration or strongest role-conditioned contextual alternatives), not loosen held thresholds.

## Cost and interface

Median per-cue full pair-feature math on prebuilt HKB field bank **5.683 ms** vs direct-source flat **5.637 ms**. HKB allocation D256 14 pages/28,672 payload B/9662 directory B; D512 8 pages/32,768 payload B/9650 directory B, 54 slots each. These are existing memory allocation counters, not total process RSS or equal lifecycle RAM. Building complete HKB+synthetic owner+all banks median345.3 ms; direct source views from already constructed owner 18.33 ms, incomparable lifecycle phases. No speed/space or HKB-vs-flat win shown; the simpler context-only gate should skip pair computation when no diagnostic requested. No runtime benchmark of this optimized fast path performed. Diagnostic all-pair O(n² × facets) bounded at 64 candidates, not scalable beyond cap.

`read_frame.py` experimental `hkb.mixture_read.v1`: typed same owner and generation, same scope/time different context, complete direct source geometry parity, stale/foreign/interference refusal, separate candidate IDs/score/margin/mix coefficients, source witness pins and rival-context witnesses. Source facts are not emitted from this frame: `source_authority=False`, `execution_permitted=False` always. It only compares the supplied second context; a general production caller needs a complete certified list of all plausible contexts, not just one handpicked rival. Caller-owned proof/geometry caches are not an authority boundary. Concurrent source changes not exhaustively tested; no runtime activation. The read-frame guards additionally reject deliberate mutated geometry cache. 8 core and 3 interface unit tests passed.

No native organism/free answer/EOS/GPU or natural language validation; synthetic source-authored fields use actual HKB code. This work concerns candidate uncertainty, not learning or perception of context in the organism itself. **Recommendation**: conservative context-compatible proposal lane as optional research control; keep pair diagnostics only when actually requested, NO-GO for promoting resonator or mixture replacement. Continue independent source provenance/physical context discrimination and qualify held noisy/sparse/reverse recall.

## Reproduction

Run in directory, with repo root on `PYTHONPATH`, `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1`. `sha256sum -c CODE_SHA256`; `python -m unittest -v test_mixture test_frame`; to independently regenerate in a fresh directory, `python run.py calibrate`, `python ablate.py lock`, `python run.py held`, `python ablate.py evaluate`. Training/cal/held raw JSON may be compressed as `.json.gz`; decompress with `gzip -dk` before evaluating saved policy checks. `ablate.py lock` explicitly fails if held exists. Read frame tests are contract checks separate from the locked metric experiment.
