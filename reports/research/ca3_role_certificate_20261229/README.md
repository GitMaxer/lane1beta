# Role-certified CA3 admission + ordered sensory residual

## Decision

The earlier [admission audit](https://github.com/GitMaxer/lane1beta/tree/c272e90e474802f55b849d1c9f3c2d6c2d8c142e/reports/research/ca3_admission_control_20261229) tested a source guard: no false merges but no paraphrase sharing. The native project already contains two relevant primitives:

- [role_alignment.py](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/role_alignment.py#L290-L349): learns variable-span correspondence from paired source views, preserves unrecognized input/tail.
- [query_preparation.py](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/query_preparation.py#L135-L210): label-free ordered binding plus temporal transmission and normalized combination.

Use these **without replaying retrieved CA3 poles into the write address**. First require a full-frame, unique, reversible span transport into a canonical source representation. Then use the native ordered sensory residual on that certified representation. The raw lexical cue remains separate: an unlicensed frame cannot bypass the raw similarity guard by crossing cue spaces. The existing CA3 writer and trace registration remain unchanged in this detached experiment. The optional detached read admission checks that the actual native cleanup row independently matches the source/certificate owner; it never looks up an output to override the selected row. This is a feasibility demonstration and safety reference, not a learned general semantic system or production change.

## 1. Independent paired sensory calibration and first held-out matrix

Three active/passive relation families (follows, visits, guides); 3 paired source observations per relation (9 pairs), no output IDs used in calibration. Five new actor/patient/contrast triples, including multiword BPE fillers; 2 seeds 71/72, both arrival orders except exact repeat. 510 paired component cases (1,020 arm trials). See fixed [plan](PLAN.md) and [fixture](fixtures.py). Actual public GPT2 BPE and Flat 4x256 64D VSA/temporal query, actual CA3 component writer/trace and cleanup; controlled labels used only for evaluation and native trace imprint. No physical ticks or whole-organism training.

| Category | Raw source guard | Role certificate guard |
|---|---:|---:|
| Licensed active/passive equivalent, share /60 | 0 | 60 |
| Exact repetition, share /30 | 30 | 30 |
| Contrast, separate writes /360 | 300 | 240 |
| Contrast, deferred /360 | 60 | 120 |
| Contrast, false shares /360 | 0 | 0 |
| New uncalibrated cleft paraphrase, deferred /60 | 60 | 60 |

Ordered role identification works for the independently calibrated syntactic transformations, but both directions of role swap can be close in the canonical dense space. The native 64D bag-like cue loses order sensitivity. Thus canonicalization alone is insufficient; the confidence guard increases deferrals.

**Critical negative control:** deliberately coherent but incorrectly paired observations (actor/patient swapped) also fit reversible role maps. 30/30 swapped held-out pairs falsely certify equivalence. Mixed/ambiguous inputs can be refused, but round-trip syntax cannot prove correct semantic alignment. This is an identifiability limitation. Correct pairing is externally supplied in this experiment, not independently discovered by Ziwago. Do not equate invertibility with meaning.

## 2. New held-out actor spans, no D increase

Post-first-matrix development with a new [plan](followup_plan.md). Four new actor/patient/contrast triples, 3 relation families, two seeds, both orders except repetition; 456 paired cases / 1,368 arm trials. A third arm uses existing `build_ordered_residual` on canonical full BPE with the **sensory cue only**, not the recalled pole. New cross-family contrast included. Preserve raw overlap veto when either side is not independently certified.

| Category | Raw guard | Certificate only | Certificate + native ordered cue |
|---|---:|---:|---:|
| Licensed equivalent shares /48 | 0 | 48 | 48 |
| Exact repetition shares /24 | 24 | 24 | 24 |
| Contrast, both distinct writes /336 | 288 | 240 | **336** |
| Contrast, deferred /336 | 48 | 96 | **0** |
| Contrast, false shares /336 | 0 | 0 | 0 |
| Contrast, both correct chosen-row retrievals /336 | 288 | 240 | **336** |
| Unseen cleft equivalent deferred /48 | 48 | 48 | 48 |

In both directions of role swap: 96/96 distinct writes and correct native cleanup with the chosen ordered cue, versus certificate-only 0/96 distinct. No threshold fitting, no change to 64D or actual CA3 writer. All candidate old traces remain intact. This is a controlled in-distribution syntactic transfer and raw-unknown abstention result, not a semantic benchmark or proof of generalization to natural language. The new entity split is distinct from calibration and first held-out entities, but the follow-up was constructed after seeing the first result.

## 3. Shared bank stress, multiple rivals, not isolated pairs

After the second matrix, run four actual isolated native CA3 banks (two seeds × two variants). In each: 48 distinct controlled events in deterministic shuffled order (base, role reversal, replacement, negation), then 12 corresponding licensed passive views plus 12 unlicensed cleft paraphrases shuffled. 72 attempts per bank, 288 attempts across four banks, all response labels distinct across distinct events, same across equivalent event views. No full Flat training.

| Per-seed metrics | Certificate only | Certificate + ordered |
|---|---:|---:|
| Unique poles allocated | 36/48 | **48/48** |
| Licensed repetitions accepted | 6/12 | **12/12** |
| Ambiguous traces | 0 | 0 |
| Admitted correct native cleanup /72 attempts | 42 | **60** |
| Unlicensed cleft read admitted | 0/12 | 0/12 |

All 120 admitted reads across ordered banks return correct controlled native trace, but **only 4/24 unknown cleft variants select the correct trace in the ungated native cleanup** (certificate-only: 12/24). The new address can degrade unknown-form retrieval. The extra source/certificate read gate abstains on all 24 of those unknown variants, preventing an unverified episodic trace from being treated as an answer. This is not a solution to unknown language, and cannot justify activating the mechanism in the main runtime.

## Interpretation and engineering direction

The most useful result is conditional: existing structural transport can solve known equivalences and existing order binding can separate swapped roles in the same dimension, without a new tokenization scheme. Treat a role certificate as a proposal from learned correspondence, validate using independently observed semantic/causal evidence, retain raw sensory evidence and allow uncertainty. The system that acquires reliable equivalence evidence is the missing core step. Coherently wrong pairs demonstrate why self-confirming recall is not that evidence. Real contextual scope, negation, quantifiers, polysemy, multi-clause forms, unknown grammar, profile versioning, compaction, capacity and persistence need qualification. Do not use the literal input lookup as a permanent semantic dictionary. Require fresh full A acquisition before A→B retention and actual free generation gates, including genuine held-out equivalent and incompatible utterances, with physical training and GPU tests. This branch is a research harness only.

Scientific background:
- Gentner (1983), [Structure-Mapping](https://www.sciencedirect.com/science/article/pii/S0364021383800093): relational structure and systematic correspondences can support analogical transfer.
- Hummel & Holyoak (1997), [Distributed Representations of Structure](https://reasoninglab.psych.ucla.edu/wp-content/uploads/sites/273/2021/04/Hummel-Holyoak.1997.pdf): dynamic binding of objects and predicates motivates retaining order/roles independently of lexical similarity.
- McCoy, Pavlick, Linzen (2019), [HANS](https://aclanthology.org/P19-1334/): controlled lexical overlap and syntactic examples expose spurious semantic heuristics. The present fixtures are separate small hand-built tests, not HANS evaluation.

## Reproduce

Pinned source `4aa429014f4a06ddc96b5140081389e98d477b6b`, runtime source SHA256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Public assets and native source checked before each run. Main at publication was 7a30b5f6a17fd754ae465d53cf2972f32e7eccf7; native source unchanged. One CPU thread, actual torch 2.16.0+cpu; no CUDA, no physical ticks, no learned weight changes outside detached local controlled CA3 writer. 14 focused certificate/receipt tests + 15 existing native role-span/hybrid tests passed, full CI not run. Receipts compressed, hashes and aggregate metrics in `summary.json`. All stages are reproducible from clean pinned checkout plus public local GPT2 assets:
```bash
export PYTHONPATH=/path/to/pinned/checkout
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python probe.py --source /path/to/pinned/checkout --assets /path/to/assets --out new_receipt.json
python ordered_followup.py --source /path/to/pinned/checkout --assets /path/to/assets --out new_followup.json
python bank_probe.py --source /path/to/pinned/checkout --assets /path/to/assets --out new_bank.json
python -m unittest -v test_certificate.py
python -m pytest -q -p no:cacheprovider /path/to/pinned/checkout/tests/test_role_spans.py /path/to/pinned/checkout/tests/test_role_hybrid.py
```
The multi-rival bank probe was first run without read admission and then identically rerun with the detached read certificate; archived receipt is the latter run. No runtime, default/main, neuromorphic, or production profile changes.
