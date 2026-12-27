# Round 06 — observed role/filler spans must own native CA3 addresses

Base: `cb16ef339b45f43fb7a0eda2b58cb0411b7a8ccd`. CPU PyTorch 2.6.0, one thread, small existing Flat fixture. No G3, GPU, official trainer, learned weights, role VSA operator or speech trace changes. **Rank E5 I4 C1 R2 = 13** (real native address defect, impact conditional on learned bindings; bounded lexical patch; intentionally changes previously false cue routes).

## Reproduced actual defect

Register two learned bindings using the actual role binder: filler `bottom-up` → `basal dendrites`; filler `basal` → `signals`. The user input is `bottom-up integrate basal`. Both bindings are discovered by the real extraction call. The correct simultaneous source-span projection is `basal dendrites integrate signals`. Baseline sorts fillers longest-first, then mutates the already-rewritten text; the shorter second filler matches the newly inserted canonical word `basal`, yielding `signals dendrites integrate signals`. Consequently the native CA3 query selects the wrong preimprinted pole at full resonance, not merely a lower confidence.

| Matching learner imprint (actual ReadoutBanks) | Baseline | Candidate |
|---|---:|---:|
| Canonical address | signals dendrites integrate signals | basal dendrites integrate signals |
| Native selected CA3 pole | 1 | 0 |
| Resonance | 1.15 | 1.15 |

Additional structural examples: explicit cyclic substitutions collapse two originally distinct words into one; learned multiword `red apple` is falsely extracted from `bred applet`; unrelated `educate` blocks a learned canonical `cat`; explicit empty source can generate text despite no observed filler. These are identity/lexical-address errors, not proof of semantic correctness of learned bindings.

## Candidate

Discover complete source spans only, retain prior longest-filler-first stable precedence for overlap, mark original spans claimed, and materialize replacements once in original positional order. Inserted canonical text is never searched. Match canonical presence and learned multiword spans on literal word boundaries rather than unrelated substrings; keep single-token extraction and existing ordinary domain policy. Ignore empty explicit source. No rewriting of outgoing motor tokens, no new learned rules or retrieval thresholds, no modifications to the VSA manifest, CA3 geometry, tensors or training schedule. Empty binding path is unchanged. Complexity: scan the prompt once per binding, O(text length) claimed-mask space; no tensor or CUDA work.

## Receipts

- 9 focused tests, including actual native learned extraction, CA3 imprint and pole selection, explicit cycle, case, overlap precedence, ordinary punctuation, canonical and filler boundary, and empty source. Baseline failures reproduced; candidate 9/9.
- Role/query/readout geometry, event binding, CA3 and content-form targeted suite: **184 passed, 3 skipped** (5.84 s). This includes the 9 new tests.
- Wider initial comparison (8-test version before final empty-source case): baseline 28 pass/15 fail/9 errors; candidate 33 pass/10 fail/9 errors, identical pre-existing fail/error names except the five corrected regressions. Remaining V19 fixture errors (missing neuromod reference / apical assertion) and unavailable GPT2 assets are outside this patch and were not hidden.
- Separate paired parity fixture: **30/30** ordinary cases byte-identical JSON records, actual native CA3 query result bytes (FP32), extraction/rewrite text, selected index/resonance/salience, and complete raw serialized state SHA of role binder, readout, dialogue before/after. Evidence JSON includes all ordinary records once and both adversarial records. This is not a full-core/checkpoint SHA or language-generation parity.
- Existing tiny fixture uses discrete local synthetic vocabulary; no GPT-2 assets or private dataset. No claims of production prevalence, useful language recovery, or T4 performance. Ambiguous multiple valid fillers for one role and overlapping same-head arcuate legacy pointers remain separate questions (native motor does not use pointer replacements). No new global interpretation of ambiguous role bindings.

Reproduction: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_06_role_memory.py`. Inspect evidence in `round-06-role-memory-evidence.json` and compare the adversarial canonical/indices/output fields. Ordinary SHA covers compact sorted JSON of ordinary_shared_records.
