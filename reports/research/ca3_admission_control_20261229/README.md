# CA3 admission: separate sensory evidence from associative recall

## Finding and decision

Most promising immediate stability issue: **the retrieved memory can become the address at which a new experience is written**. Pattern completion is useful for inference but not by itself evidence that a new episode is the same episode. The previous modulo-address audit tested the writer with raw/filtered query pairs. This follow-up tests the actual upstream clause/decoder route and compares an isolated source-only admission reference.

Mechanism in the pinned native source:
- [Flat training](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/organism/flat.py#L4332-L4390): compute sensory query, then prepare and aggregate the selected poles, then copy that result into `memory_query`.
- [Query preparation](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/organism/flat.py#L2470-L2519) and [clause selection](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/organism/flat.py#L5497-L5539): a retrieved pole can replace the original cue; the content-only representation explicitly filters "not", "no" (length), "and", "or", "on", "in".
- [Writer](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/parts/banks.py#L16-L52) merges at cosine >= .985, then combines source and response SDR. At full capacity it mutates the selected existing pole even below the threshold.
- [Trace registration](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/readout.py#L378-L400): incompatible outputs make the single trace ambiguous; this is a deliberate safety behavior, not the root defect.

The reference patch is **not a runtime patch**. Preserve raw full-input evidence separately from retrieval. Accept exact same observed ordered source only if the existing pole is still the native winner and meets the threshold; allocate a new row when its raw cue is below the existing writer threshold; otherwise defer without modifying the bank. Likewise defer novel input at capacity instead of overwriting. This is a conservative safety reference, not a learned semantic identity map. A differing source is not proof of differing meaning. A matching source can have genuinely different context/response; this reference does not resolve that.

## Experiment 1: prespecified controlled component matrix

[Plan](PLAN.md) and [fixed source-text fixture](fixtures.py) created before the first run. Actual untrained public GPT-2 BPE, 64D VSA/temporal query from Flat 4x256, actual native clause selection/decoder aggregation, actual native CA3 writer and trace registration; no prep ticks in this first experiment. Independent isolated readouts per trial/arm. Two seeds 71/72, both arrival orders except identical repeats; 12 hand-labelled families, 120 paired cases, 360 arm runs. Labels are independently assigned artificial response tokens (same for paraphrase/repeat, different for contrast), not learned answers. No response label enters the guard. Correct retrieval means row index, not generated language.

| Cases | Stock snapped writer | Raw full-input writer | Raw + source guard |
|---|---:|---:|---:|
| Contrast, false shared poles /48 | 48 | 24 | 0 |
| Contrast, both distinct writes /48 | 0 | 24 | 24 |
| Contrast, deferred /48 | 0 | 0 | 24 |
| Contrast, first trace remains unique and original /48 | 0 | 24 | 48 |
| Exact repeat, shared pole /24 | 24 | 24 | 24 |
| Equivalent paraphrase, shared pole /48 | 48 | 0 | 0 |

All 48 stock contrast second writes had cosine >= .985; raw input cosine is below that threshold in 24, including referent replacement and modal/ownership/order/comparison contrasts. Both seeds separately reproduce 24/24 stock false merges and 12/24 raw false merges. Of the 24 guard admitted contrast pairs, both actual native clause retrievals find their own written poles in 20/24; direct native cleanup using full raw cue + full source SDR does so in 24/24. This does **not** solve retrieval for cases deferred or semantically equivalent cases. The guard explicitly preserves all six recorded native bank/trace tensor digests when deferring.

Four families (negate, absence, boolean, preposition) produce identical content IDs and bit-identical filtered 64D cues despite distinct original BPE, in 16/48 contrast trials. Example: "The copper switch is active." versus "The copper switch is not active." Seed 71 raw cosine .9987, filtered cosine 1, stock writer cosine 1. This is actual information discarded by the clause path: no downstream width or decoder can recover source distinction from that identical filtered cue alone. In other families the original source is distinct but associative completion collapses the write address nonetheless.

Raw cosine range: equivalences .5565–.9076, contrasts .6145–.9991. No monotone "merge if cosine >= threshold" can accept every paraphrase and reject every contrast here. In particular to reject all contrasts a threshold above .9991 rejects all 48 paraphrases. With raw + guard paraphrases are duplicated, so the guard fails a semantic consolidation gate; do not activate it in production.

## Experiment 2: real stock preparation with physical ticks

Post-component corroboration (not a blinded independent holdout): base first; 4 contrast families and 2 equivalent paraphrases, 2 seeds, stock vs guard. Fresh native Flat per case; exact `_prepare_language_query(...fast=True, hippocampal_learning_override=False)` plus `_decoder_query`, actual query and motor preparation, actual CA3 component writer. 24 runs, 96 physical ticks total, chemistry/cortex/mesh clocks agree, actual no SLL updates; bank/trace digests identical across each physical preparation before controlled imprint. No response-learning or free decoding.

| Cases | Stock | Guard |
|---|---:|---:|
| Contrast, false merges /8 | 8 | 0 |
| Contrast, first trace preserved /8 | 0 | 8 |
| Contrast, distinct admitted /8 | 0 | 4 |
| Contrast, deferred /8 | 0 | 4 |
| Paraphrase, shared /4 | 4 | 0 |

All four physical guard deferrals left the six bank/trace tensors byte-identical. This verifies the causal preparation route on actual ticks, not native end-to-end acquired/retained A/B or semantic behavior.

## Scientific rationale and remaining design

- Leutgeb et al. (2007), [Science](https://pubmed.ncbi.nlm.nih.gov/17303747/): graded environmental changes alter dentate and CA3 representations; separation and completion need distinct evidence.
- Neunuebel & Knierim (2014), [Neuron](https://pmc.ncbi.nlm.nih.gov/articles/PMC3904133/): simultaneous DG/CA3 observations show completion can restore coherent stored representations despite disrupted inputs. This is motivation for separating read and write addressing, not a proof of this software mechanism.
- Kumaran & Maguire (2007), [J Neurosci](https://pmc.ncbi.nlm.nih.gov/articles/PMC2572808/): associative novelty may depend on comparing overlapping current input with recalled experience; suggests learned mismatch evidence, not hardcoded text/answer rules.
- Chen et al., [Hippocampus](https://pmc.ncbi.nlm.nih.gov/articles/PMC3529001/): human CA1 match/mismatch results motivate a comparison path distinct from CA3 recall.

Next conceptual design: preserve source evidence in its own bounded sensory trajectory before filtering, let CA3 recall propose a candidate instead of certify identity, combine learned relational/role/order evidence and mismatch with an uncertainty-aware admission step, defer/retain ambiguous experience rather than imprinting it into an existing trace. Exact source provenance here is a **diagnostic control**, not a proposal to replace learned structural representations with a dictionary. Separate acceptance of new experience from later consolidation of genuine paraphrases. No radical dimension change, no live neuromodulation change, no hardware work. Before production: first qualify fresh A acquisition, then conduct longitudinal matched STOP/CONT and role/negation/paraphrase A→B tests across seeds with physical updates; require correct held-out paraphrases, non-destructive capacity behavior, persistence/compaction/remapping and read-only inference invariants. Compare actual GPU baseline once available. The safety result is real but incomplete; deliberately no modification to runtime or defaults.

## Reproduction and artifacts

Pinned source commit `4aa429014f4a06ddc96b5140081389e98d477b6b`, runtime source digest `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Main at publication was 7a30b5f6a17fd754ae465d53cf2972f32e7eccf7; native source unchanged between pins. BPE asset hashes checked by both scripts. CPU one thread, two seeds; detailed row receipt archived with gzip, no raw user data or external model. `summary.json` includes readable per-family witness rows and uncompressed receipt SHA. Physical receipt uncompressed SHA-256: `ab99fb16e7e15663fbf477632a7ef9bf76b1f832b65d93e2b1589ea310d73a15`.

Using project dependencies and a clean checkout pinned exactly to the source above:
```bash
PYTHONPATH=/path/to/pinned/checkout OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python probe.py --source /path/to/pinned/checkout --assets /path/to/assets --out new_receipt.json
PYTHONPATH=/path/to/pinned/checkout OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python physical_probe.py --source /path/to/pinned/checkout --assets /path/to/assets --out new_physical_receipt.json
python -m unittest -v test_admission.py
```
13/13 focused detached reference and receipt assertions passed; full CI/GPU not run for this report-only branch. Raw matrix and physical receipt are archived; `tests.log` is the actual focused run.
