# P75 (M03/M04) — bounded source role suggestion, lexical transfer and identifiability

## Purpose

P69 role-local usage is useful only with lawful independently witnessed input type. P75 investigates a small source-only direction/role **proposal**, not new authority, parser activation, target predictor or a learned Ziwago organism. Motivation HD/VSA archive #61, #89, #149, #298: compositional separation, role–filler structure and instance-based contextual representations. Current common ThetaGammaRoleFillerBinder (ziwago/cognition/memory/role_filler.py) uses a dynamic STDP filler-to-role map and span rewriting; role_alignment.py transports observed correspondences; query_preparation.py supplies a distinct ordered whole-query residual. None is automatically a general source role authority. P75 deliberately starts from the actual source correspondence grammar already present in prior native CA3 component experiments, not adding hard-coded world semantics or touching runtime.

Actual native BPE source receipt from prior role-certificate CA3 component fixture (same pinned archive SHA as P53/P56/P58, 218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a). Verified all **1020** archived source text/BPE row occurrences exactly by re-encoding with the native tokenizer and byte-reversing. These are repeated source receipts across seed, order and category, not 1020 independent sentences. Native tokenizer and CompositionalVSABPEEncoder source hashes checked, official public vocab/merges hashes, CPU Torch2.6.0+cpu. Actual source token encoder used for HDC marker/lexical features, but no cortical preparation, SLL, spikes, W, learning of semantic role, source-row or answer authority. No teacher answer IDs are present in proposal inputs.

## Split and inductive bias

The archive provides actual aligned active/passive source pairs across three relation families (follows, visits, guides). The two original native seed records have identical source calibration pairs and source transport maps, so deduplicate before fitting. First two noun pairs in known families follows+visits: **8 unique source frames, 16 candidate role slots**. Third noun pair in same families: **4 calibration frames, 8 slots**, disjoint whole noun spans. The known source map's exact active orientation (first active subject as AGENT, second as RECIPIENT/patient) is an externally supplied syntactic-label convention; the observed paired passive source correspondence reverses the slot order exactly. Fit role labels from this source direction and verified corresponding spans, not answers. Thus correctness concerns the fixture's binary grammatical roles, not universal thematic semantics or proof of independently learned equivalence. Multiword noun slots are actual BPE spans.

Learn/verify common source anchors from the active/passive masked maps: fixed determiner, terminator, active verb slot, passive auxiliary/verb/by marker, two candidate spans. A deliberately explicit bounded slot detector finds two *untyped* spans from BPE order and markers; orientation is assigned separately. It cannot recognize arbitrary language, and the known verb inventory is built from fit-only source observations. Known and unseen relation are separated by exact observed voice+verb IDs. Fixed safe grammar restrictions before scoring: no malformed/incomplete source, repeated clause terminator or ambiguous determiner, coordination/negation/control punctuation in candidates. These are small fixture heuristics, not a proof all unknown ambiguous natural utterances are recognized.

Held unique source sets deduplicated across seeds and both arrival orders:
- 50 valid known-verb sources with entire noun spans absent from fit/cal (individual constituent token overlap is possible).
- 25 valid sources from wholly withheld verb family guides (active/passive both verb IDs withheld).
- 15 negation, 15 tail contradiction, 15 unknown-predicate substitutions, 15 entirely unseen cleft-equivalence template. These are unsupported by the fixture gate; cleft is semantically equivalent by original annotation but outside registered grammar.
- 8 independent synthetic coordination, malformed, contradictory or incomplete source strings.

Total143 unique evaluation sources, scored under two native encoder/codebook seeds71/72, **286 evaluations, not 286 independently sampled source texts**. Held truth is posthoc evaluation of the archive's explicit source directions; proposals receive only full observed token IDs. Codebook fit uses actual source observations only; rule assumptions are explicit. No data split or threshold tuned from held outcomes.

## Models / controls

- **Simple grammar orientation map:** strict structural and known-voice/verb gate, apply orientation learned from provided source pairs. This is the strong small baseline.
- **Structural HDC:** same strict detector and known verb gate; represent candidate slot as generic query marker, other span as generic other marker, relation as generic verb slot. Use actual native token bipolar code for retained syntax tokens, independently seeded position mask/permutation (not role-labeled), sum/normalize into 2048D feature; role prototype sums fit source labels. Thus lexical identities are deliberately masked and role slot structure carries signal.
- **Lexical HDC:** same detector, keep other span and relation lexical codes, candidate itself masked. Tests interference from lexical contexts/length on transfer; same dimension/prototype method.
- **First-slot-as-agent** and seeded random orientation controls, same strict syntax/verb mask.
- **Shuffled prototype labels:** calibration must pass exactly same rule. No posthoc trying a new shuffle. Coherently inverted source-label adversarial control additionally flips both fit and calibration labels, preserving source alignment/reversal consistency.
- **Relaxed unknown-verb structural HDC:** intentionally removes known-verb membership guard, with no authority. Tests whether structural geometric competence alone qualifies typing new relation; never an active option.

For each HDC model, take half the minimum correctly signed margin on the four fit-disjoint calibration frames if all eight slot observations have positive margin; otherwise unqualified abstain. A full proposal requires both slots confident and complementary. Actual structural min margin .0690735/.0620778 seeds71/72, lexical .0453719/.0400496, shuffled negative both (−.265613/−.231009). Coherent inversion obtains exact same positive min margin as truthful structural model against its consistently wrong calibration labels. No output lookup, native role authorization, or score-based fact inference.

## Results

All counts below combine two codebook seeds (same held source texts, unique text denominators above).

| Held source class | Grammar | Structural HDC | Lexical HDC | First slot | Random | Shuffled HDC |
|---|---:|---:|---:|---:|---:|---:|
| Known-verb held nouns, correct /100 |100|100|56|40|55|0|
| Known-verb held nouns, abstain /100 |0|0|44|0|0|100|
| Known-verb held nouns, wrong /100 |0|0|0|60|45|0|
| Entire withheld relation, abstain /50 |50|50|50|50|50|50|
| Unsupported source/template, abstain /136 |136|136|136|136|136|136|

The structural role feature ties explicit small orientation grammar on all known-source transfer and reversal tests; no improvement over simpler source template. Lexical HDC passes cal yet abstains on44/100 valid held sources, no admitted wrong direction. It does not improve robustness. Both held-source role classes jointly correct for grammar/structural on20/20 active-passive equivalent pairs,20/20 active exact role reversals,20/20 passive reversals,20/20 replacement pairs. These are 10 unique pairs/category ×2 encoders; pairs reuse input examples and should not be considered extra independent tests.

**Unknown relation falsifier:** strict models correctly refuse all50 completely withheld legitimate verb-family evaluations, so there is no evidence of authorized novel relation typing. Relaxed structural HDC predicts correct grammatical orientation50/50 of those, but confidently proposes all30 structurally valid held unknown-predicate substitutions (e.g. unknown relation not established by source evidence). It succeeds only at syntax shape; a new transitive verb versus an unauthorized relation cannot be distinguished by masking verb identity. Explicit source authority is required before promotion. It still refuses all remaining106 unsupported syntax/negative source evaluations. Structural alignment cannot certify meaning.

**Coherent wrong-label identifiability:** inversion of both fit and cal source labels passes exactly the same margin calibration and proposes wrong roles100/100 known held evaluations. Active/passive equivalence preserved20/20 and directional reversal property retained20/20, but correct pair labels0/20. Pair consistency and geometric margin alone prove neither true actor/patient orientation nor semantic role identity. Wrong fit authority cannot be repaired by self-consistent held structure. Keep genuine independent source orientation evidence next to the proposal.

Both actual encoder base bins and projection tables remained exactly unchanged in2/2 runs. No proposal ever activates P69 typed stats or native event registration. All sources with unknown verb, unrecognized grammar, conflicts or incomplete input refuse in qualified strict model. The finite grammar may still miss novel ambiguity not present in fixture; does not establish safety on open language.

## Disposition

Conditional role-label proposal can be isolated for exactly licensed known syntax and independent observed direction, with evidence of complementary slots and source span integrity; the smallest explicit orientation map already performs identically to structural HDC. **NO default/HDC superiority or general learned role typing.** P69 requires authoritative role evidence, not this geometric suggestion. If integrating proposal later, keep proposal vs external current role/fact owner certificate distinct, verify actual native source receipts plus ambiguous/unknown/refusal behavior on new independently annotated verb/template families and acquired states; use independent negative coherence tests. Do not mask lexical relation for admission or conflate familiar source syntax with genuine semantic fact acquisition. The observed novel-verb false acceptance and coherently inverted labels are stronger causal cautions than passing masked-structure tests. No shared/main/runtime edits.

## Reproduce

From repository root, pinned source files and official GPT2 assets:
    
    E=experiments/knowledge_core_unification
    PYTHONPATH="$PWD" python "$E/purple_hdvsa_role_proposal_v75/run.py" reports/research/ca3_role_certificate_20261229/receipt.json.gz /path/to/data/gpt2 --out /tmp/p75.json
    cmp /tmp/p75.json "$E/purple_hdvsa_role_proposal_v75/results.json"

Exact native BPE re-encoding proof, train/cal source split checks, observed map correspondences, fixed result assertions, static encoder snapshots and two full repeat outputs byte-identical.
