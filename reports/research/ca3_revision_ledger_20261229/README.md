# CA3 revision after refuting a role hypothesis: provenance, dependency closure and exact staged replay

## Main finding

The preceding [independent confirmation audit](https://github.com/GitMaxer/lane1beta/tree/553b93f3eff32005de1ebf03232fef398c88b9a9/reports/research/ca3_independent_witness_20261229) established that internally consistent evidence can still be wrong. The next question is how to change the hypothesis without destroying previously observed facts. This study tests a **detached native CA3 component** revision with complete source receipts, not physical full-organism unlearning.

The [native writer](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/parts/banks.py#L16-L52) is non-injective: cue threshold .985, SDR merge by coordinatewise maximum, salience maximum, global SDR usage += .25 per episode. [Trace registration](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/readout.py#L378-L400) deliberately erases conflicting sequence content and marks the row ambiguous. Two actual native histories, same source and cue but response traces A→B versus B→A, reach **identical six native tensor bytes and identical links/row assignments** in both seeds. After deleting the second event, one must retain [4077,50256], the other [7872,50256]. A final bank cannot distinguish these histories. Correct selective revision needs independently stored observed source/target provenance; inverse synaptic arithmetic or a new role map alone cannot reconstruct what was erased.

## Proposed exactness contract

[Prototype](revision.py) in a detached receiver:
1. Bind authenticated ordered observations (stable event ID, original source IDs, interpreted cue IDs and actual 64D cue digest, response/content IDs, modulation gain) and directed link intent ledger to the receiving native state. Verify complete old state: actual native prefix row selection and allocation order, SDR maximum, salience maximum, trace consistency, exact .25 usage increments, and link intents. Validation scans all old receipts/rows; this is not a time-performance result. A seal is a change detector, **not authority**. Unit negative control confirms that a forged/resealed history can also verify if the native final state is identical; source receipt authenticity must be provided outside this check.
2. On correction, rederive affected sensory cues from **original BPE**, not old recall or response. Keep responses and gain unchanged. Close over all old events sharing affected poles, since one trace may mix multiple observations. Replay the closure in chronological order through actual native write and trace methods.
3. Prove cross-partition separability in both directions. Every corrected event vs retained pole, and every retained event vs newly created pole must be below conservative .9849. Otherwise refuse, or expand the old row/event dependency closure monotonically and retry under a caller-supplied budget. All-events fallback is just full replay. Native full-capacity adaptation (4096) is expressly outside this reference contract; the event-count boundary is conservative.
4. Clone the six fields, compact with native `retain_ca3_poles`, replace affected rows, reconstruct quarter-lattice global usage by subtracting contributions of the superseded events and adding replayed contributions. Reorder rows by first allocation chronology, remap stable event ownership, rebuild native links in observed link-intent order. Never impose the wrong trace by unconditional upsert. If still genuinely conflicting, leave ambiguity.
5. Produce staged state only, with no mutation of original bank. Full replay of corrected receipts is the exact counterfactual oracle. A live installation must additionally bind the real owner/coordinate version and origins, invalidate cached pole/trace addresses, verify persistence and rollback, and account for all downstream physical changes. Existing [native append candidate](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/ca3_batch.py) has checked append-only staging constraints, not this revision contract. Existing SWS sanitization invalidates the apical-pole cache on compaction, which a new memory revision transaction must respect.

## 1. Prespecified native role correction experiment

[Plan](PLAN.md), actual GPT2 BPE, Flat 4x256, actual 64D role-certified ordered residual, source-aware native writer and link method. Three relation families, four held-out pairs, both actor directions and active/passive observations, 48 controlled observed events per bank, three choices of coherently faulty family, two shuffled chronologies and two seeds 71/72. Deliberately wrong map, supplied correct version later. Controlled response IDs are chosen independently of cue selection. No learned response production or physical ticks here. Repeat of the final code with naive score diagnostic is archived as `receipt_v3.json.xz`.

| Result | Verified |
|---|---:|
| Exact staged revision versus full sequential replay (six tensors, links, event ownership) | **12/12** |
| Old ambiguous traces → corrected ambiguous traces (8 per scenario) | 96 → 0 |
| Full oracle writes vs selective writes | 576 vs 192 |
| Unaffected row instances exactly retained | 192 |
| Actual native cleanup on revised ordered cues, exact oracle equality and correct controlled trace | **576/576** |
| Tampered/missing/duplicate ledger, untracked or resealed usage, expected rejection | 60/60 |

Only 8/48 event cues changed per case (passive forms); mandatory closure adds 8 active observations sharing those rows, so 16/48 replay, 8 affected rows, 16 unaffected rows retained. Two orders are repetitions on the same fixtures, not independent samples. Cross-partition max cosine <= .889046. Revision result is exact **counterfactual replay of native component**, not correctness of independently learned semantics.

**Global state matters.** Deliberately omit the subtraction of old-event contributions while still retaining/replaying row tensors, so local content, traces and links match but `sdr_column_usage` carries historical superseded imprints. All 12 naive revisions differ from oracle: 66 usage bins per case, max +4.0. All **576/576** native cleanup resonance scores differ (max absolute .0173), including **384/384** on queries for untouched rows. Top-1 winners remain the same on this fixture; do not claim a behavioral failure that was not observed. Because IDF weights are global, local row exactness alone does not ensure local behavioral equivalence. Native pruning may intentionally retain historical usage; the correction here has the explicit target of replay of corrected observations, not a claim that existing pruning has an implementation bug.

## 2. Adaptive closure when corrected rows intersect neighbors

[Follow-up plan](adaptive_plan.md). Two fixed actual cross-partition controls correctly refuse simple local revision because a corrected passive cue now exactly intersects a retained active cue. Extend to 12 scenarios: three relations, two seeds, existing and revised events with duplicate observations and links, unrelated retained poles, matching versus contradictory response labels. Starting from two affected events, closure detects the retained rival, absorbs its two event members and repeats; final four of seven events, three unrelated rows retained. Two-pass closure performs six local writer calls (2+4), versus seven full replay calls. This illustrates actual replay work, not a measured runtime speedup. Wider dependencies may exceed full replay cost; use budget and fallback rather than pretending all revisions are local.

- 12/12 exact native stage vs full replay (all six fields, links and ownership). Original bank byte-identical.
- Simple fixed-partition path refuses 12/12; budget of 2 events refuses 12/12 without changing state.
- Same target: 6/6 one unique shared corrected trace. Contradictory target: 6/6 one correctly ambiguous shared trace; the prototype refuses to make an invented choice.

The closure is conservative; test includes two-round expansion, not arbitrarily long dependency chains. Capacity boundary, invalid revised cues and changed response labels are unit-level refusal tests, not actual full-bank capacity experiments.

## 3. Actual stock query preparation: important remaining limitation

Follow-up physical corroboration compares old, staged and full oracle banks inside fresh native Flat owners on a fixed set of eight original prompts per seed (two entity pairs, both directions, both forms). Native `_prepare_language_query(...fast=True, hippocampal_learning_override=False)` plus `_decoder_query`, real query and motor preparation, no SLL credit updates. 96 real physical ticks total, clocks agree; CA3 bank digests unchanged across prep. Staged and oracle actual query SHA, selected row, trace, ticks and active zones **identical across all 16 prompts**.

But the stock default clause route does not use corrected ordered source certificate for its own query. Actual controlled trace correctness: old **0/16**, staged **6/16**, full oracle **6/16**. Thus restored bank is exact and native ordered-cue cleanup works, but the normal inference path still fails in 10/16 on this fixture. This is a separate read-address limitation, not solved by revision. No scope inflation to actual free-running answers or end-to-end acquired/retained A/B.

## Research interpretation and promotion gates

Useful analogy: [Bourtoule et al., Machine Unlearning](https://arxiv.org/abs/1912.03817) motivates limiting dependency scope and replaying affected partitions; our detached CA3 update is not SISA and does not unlearn physical weights. [Bourgaux et al., Semiring Provenance for Datalog](https://proceedings.kr.org/2022/10/kr2022-0010-bourgaux-et-al.pdf) motivates source-sensitive deletion/recomputation for aggregate information. [Sinclair et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8713973/) experimentally study prediction errors and episodic memory update; this motivates withholding unchecked reinterpretation, not a biological proof of the software reference.

Main practical implication: separate observed events from mutable interpretations, confirm revised relation, compute affected closure before any write, preserve old knowledge if the source ledger is not complete, and recompute global effects with the same authority as local ones. Keep read admission distinct from write revision. Before any main runtime integration: source authenticity/retention bounds, role map version/coordinate authentication, live origin ledger, apical/telemetry/dialogue cached row invalidation, links including ongoing replay queues, serialized/checkpointed migration, concurrency, native atomic slot transaction, actual physical credit and cortical/hippocampal replay consequences. Require baseline acquisition then real A→B retention and free held-out language on GPU. This reference does not undo downstream W, basal/SLL, physiology or long-term cortical consolidation, and is not an implemented general forgetting system.

## Reproduction

Pinned source `4aa429014f4a06ddc96b5140081389e98d477b6b`, runtime SHA256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Main at publication was d8bce5d6c5147b59b21cd331584a1efc85435c44, no native `ziwago/` change since pin. Public GPT2 assets verified, CPU torch 2.16.0+cpu, one thread. 9 focused unit/receipt tests + 27 existing native CA3 append/role tests + 2 native compaction/cache tests = **38 passed**. Full CI and GPU not run. Receipts compressed with XZ and SHA256 in `summary.json` and contain actual native event cue bytes represented as float32 JSON values, row digests and cleanup traces. No new runtime or default files.
```bash
export PYTHONPATH=/path/to/pinned/checkout
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python probe.py --source /path/to/pinned/checkout --assets /path/to/assets --out new_receipt.json
python adaptive_probe.py --source /path/to/pinned/checkout --assets /path/to/assets --out new_adaptive.json
python -m unittest -v test_revision.py
python -m pytest -q -p no:cacheprovider /path/to/pinned/checkout/tests/test_ca3_batch.py /path/to/pinned/checkout/tests/test_role_spans.py /path/to/pinned/checkout/tests/test_role_hybrid.py
python -m pytest -q -p no:cacheprovider /path/to/pinned/checkout/tests/test_v20_cortical_sleep_plasticity.py::test_ca3_pruning_keeps_episode_trace_status_and_link_addresses_aligned /path/to/pinned/checkout/tests/test_v20_cortical_sleep_plasticity.py::test_ca3_sanitization_invalidates_cached_apical_pole_after_compaction
```
