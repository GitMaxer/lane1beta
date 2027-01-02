# Wave 02 — neuromodulation, sensory identity and DHT retrieval

Area 2, actual chemistry/perception. Follow up [Wave 01](../wave-01-token-span/README.md) (static lexical-length weighting and grapheme structure). Main result: **actual chemistry has distinct effects after the static source cue; state-dependent hippocampal addresses can make the same input fail retrieval. A fixed source-reference shard can restore cross-state episodic retrieval while preserving the other three dynamic evidence shards.** This is a detached feasibility study, not a native runtime modification.

## Mechanism localized
- Native [Flat stimulus weighting](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/organism/flat.py#L2245-L2275) does not read the current chemical ACh. Calling that lexical heuristic cholinergic does not implement context-dependent input selection.
- Actual [integrated physical path](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/organism/integrated.py#L1341-L1442) advances physiology, validates the bundle, then TRN and FO consume ACh+NE. [FO](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/thalamus/relay.py#L95-L165) uses that sum for burst/tonic state, [TRN](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/thalamus/trn.py#L62-L136) also uses summed vigilance.
- Actual [hippocampal EC and CA3](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/memory/hippocampus.py#L1102-L1156): EC base deterministic, ACh gates EC amplitude and CA3 cue/retrieval recurrence. Four DHT modalities use EC, DG, CA3 and context. [DHT](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/memory/hippocampus.py#L2499-L2584) samples discrete codes, probes LSH and ranks cumulative salience-weighted evidence. The different modalities are not independent sensors.

## 1. Actuator seam factorial on real integrated ticks
[Prespecified plan](PLAN.md), eight short contrastive controlled texts, two seeds 71/72, eight arms, two ticks each = **256 actual Flat physical ticks**. Each arm starts from a fresh owner with the same seed. The test intercepts the consumed actuator bundle **after genuine `physiology.advance` and native validation**, replaces only planned ACh/NE/DA values, leaving other bundle fields including f_mod measured unchanged; disables learning. This is a detached causal **actuator** experiment, not evidence that endogenous chemistry could produce/clamp these combinations, nor a recalculated plasticity gate. All first-tick raw physiology bundles and exact native source cues match across arms for the same source. Native physical input/relay/DG/CA3/mesh hashes and ticks are captured. First tick is the clean comparison; tick 2 contains any recurrence.

| Controlled comparison, 32 paired ticks | Source equal | TRN, FO gate, relay equal | EC base equal | EC gated equal | DG/CA3 equal | EC / DG / CA3 / context DHT code changes |
|---|---:|---:|---:|---:|---:|---:|
| ACh .125→.875, NE .875→.125 (sum exactly 1) | 32 | 32 | 32 | 0 | 32 | 0/0/0/0 |
| Both .125→both .875 (vigilance .25→1.75) | 32 | 0 | 0 | 0 | 0 | 32/13/32/32 |
| DA .125→.875 (ACh=NE=.5) | 32 | 32 | 32 | 32 | 32 | 0/0/0/0 |

Iso-vigilance change causes CA3 retrieval steps 8→6 and mismatch increase ~.297–.583 (first tick across sources), despite the same source/EC-base/DG/CA3/DHT codes in fresh owners. Low total vigilance changes relay, geometry, DG and CA3 (up to 8 and 64 binary bits respectively), changes EC/CA3/context addresses on all 32 comparisons. Mesh/spikes hashes remain the same for the sampled two ticks; no claim that this is a learned cognitive effect. DA-only no difference in these early measured channels **does not imply dopamine is generally inactive**, especially since learning is disabled and the fresh state has limited activity.

## 2. Learned local CA3 check (not end-to-end training)
Follow-up motivated by fresh CA3 invariance: use the actual observed central relay of each source, 4 passes × 8 inputs × 2 seeds = **64 local native CA3 writes** via `Hippocampus.step(...learn=True)`, actual recurrent/sequence weight changes; reset adjacency between passes, same starting state copied for each read. These are native local memory changes, **zero full-organism physical ticks** in this subsection, no SLL credit targets or learned answers. With trained local recurrent state, iso-source low vs high ACh changes 9/16 binary CA3 patterns; in 4/16 it changes sampled CA3 modality DHT blocks (max 3/16), while EC and DG codes remain stable. Actual small recorded-owner DHT bank still identifies all 16/16 at low and high. This is conditional local evidence that ACh alters learned memory dynamics, not a demonstrated semantic neurotransmitter color. A novel/revised contextual modulation must distinguish stable identity from dynamic attention and retrieval.

## 3. Source reference shard, initially 8 owners
Native DHT separate bank: store actual central first-tick observed EC/DG/CA3/context populations for each of the 8 sources per seed with fixed salience/interleaved control. Query actual physical captured codes across all arms. Low vigilance sharply reduces source top1, despite same full raw source ID: **11/32** native DHT recall across two ticks/seeds. Continuous EC cosine diagnostic ranks the source uniquely in 32/32 at low vigilance, illustrating index/quantization/cross-state candidate failure, not complete loss of all identity evidence. Fixed probe budget has same result here; actual mismatch budgets all saturated at four.

[Follow-up plan](anchor_plan.md). Detached second index replaces only shard 0 with a fixed **pre-relay source reference code**: actual full native source q padded into existing EC coordinates, native EC projection and existing DHT quantizer. Other three shards remain observed dynamic DG/CA3/context. This changes neither native input to physical cortex nor existing owner storage; it is an index experiment requiring a future slot/provenance migration if ever used. No target ID is consulted for choosing a row. At fixed native probe budget:
- Actual eight-owner native dynamic index top1 229/256 known queries; anchor index 256/256.
- Low-vigilance subset 11/32 → **32/32**.
- 64 added physically observed unknown exact-source queries (8 new source strings, central/low, seed71/72, two ticks). Native and anchor both propose a nearest memory in 40/64, but unique source-anchor plus observed exact-byte provenance validation admits 0/64. Unknown exact source is not proof of semantic novelty, so abstention is a narrow safety policy. These new events add **64 actual ticks**.

## 4. 32-owner overlapping-prefix stress combining Wave 01/02
[Scale plan](scale_plan.md); 32 short distinct identifiers from first 16 Wave01 families under long common prefix. One duplicate glyph was replaced by a distinct glyph before execution to avoid treating identical bytes as distinct owners. Two seeds, native central/low-vigilance first/second tick, 8 further unobserved short identifiers; **320 actual ticks**. Compare three native DHT indices, stock dynamic, raw fixed source anchor, and span-balanced source anchor from Wave01. All other dynamic codes exactly the same per observation. This stress is post-hoc development, not independent natural data.

| Known source /128 queries per condition | Stock dynamic top1 | Raw source anchor top1 | Span anchor top1 |
|---|---:|---:|---:|
| Central | 121 | 128 | 128 |
| Low vigilance | 32 | **124** | **124** |
| Low vigilance in returned top5 | 58 | **128** | **128** |

Both source-anchor alternatives have 32/32 distinct quantized codes in each of two banks. The span anchor does **not** outperform raw source anchor in this specific index stress; important negative result, no justification for changing source representation solely to improve this retrieval metric. In 4/128 low-vigilance queries dynamic evidence pushes the correct source anchor below first despite returning it in top5. 64 unknown exact-source queries all produce some nearest-memory proposal, but none pass the independent code/provenance gate. No production-scale claim.

### Admission reference over the actual candidate set

Offline follow-up (`rerank.py`, `rerank_probe.py`): do not invent candidates or directly map input to an answer. Approve an actual returned DHT candidate only if the stable source anchor has a unique resident owner and recorded original BPE matches the current source; do not require top1 if proof identifies a returned top-five candidate. If the owner is absent, source unverifiable, or the anchor corresponds to multiple contextual owners, abstain.

On reused actual returned lists (not new independent trials): 256/256 known small-bank cases accepted correctly and 256/256 large-bank cases for **each** source-anchor variant, 0/64 unknown accepted in either experiment. The four scale low-vigilance misses are recovered **only because** the verified owner was already in actual top5. Actual native duplicate-owner negative control: store two real captured different neuromodulatory contexts of the same source under the same anchor, both candidates are returned; 2/2 seed cases correctly abstain. A raw source anchor cannot distinguish contextual meanings or prove paraphrase equivalence. This control is not a permanent literal-text memory dictionary or general solution to semantic retrieval; note the exact source provenance gate verifies an episodic identity, not meaning or truth.

## Implication and next priority
The current architecture already supports genuine ACh control over encoding/recurrent processing, but the early coherence-vigilance path conflates ACh and NE through their sum. Static lexical weights are not endogenous chemical attention. We should preserve a stable source witness across chemistry and use dynamic context to modulate **perception, recall policy, uncertainty, and credit separately**, not mutate source identity by changing neuromodulators. Small exact-source anchor evidence can protect against context-specific address drift, but needs true episodic provenance, multi-owner context disambiguation, scalable candidate generation/false-admission tests, persistence/remapping, native read-entry integration and acquired A→B/held-out free language checks. Compound uncertainty/coloring should not collapse ACh and NE into one scalar everywhere, but this study doesn't license arbitrary new chemical equations. Choose area 3 or 4 next (role/typing and trajectory generalization on unfamiliar expressions); investigate multi-owner context distinction and actual existing role-indexed representation work to avoid duplicated Frontier 03.2.

Primary science: [Hasselmo, Schnell & Barkai 1995](https://pmc.ncbi.nlm.nih.gov/articles/PMC6577857/) experimentally/modelled cholinergic suppression of recurrent CA3 influence; [Hasselmo, Bodelón & Wyble 2002](https://pubmed.ncbi.nlm.nih.gov/11936962/) propose separate theta encoding/recall phases; [Yu & Dayan 2005](https://pubmed.ncbi.nlm.nih.gov/15944135/) distinguish forms of uncertainty for ACh vs NE. These motivate separating source, prediction, uncertainty and associative processing, not claims that engineering actuator values are biological receptor measurements.

## Reproduce / actual scope
Pinned source 4aa429014f4a06ddc96b5140081389e98d477b6b, runtime SHA256 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71. Public verified GPT2 assets, one CPU thread, 640 actual physical ticks across successful recorded wave receipts, 64 native local CA3 writes, no SLL/cortical response learning. Failed logging attempts in two follow-up scripts were corrected and rerun; only completed receipts counted. 10 focused/receipt tests + 24 existing native thalamic admission/retrieval tests = 34 pass. Full CI/GPU not run. XZ archives and hashes in summary; stock/anchor tests controlled small banks, scale receipt records verified clock count and actual index result/code per query (full native population traces retained in first and unknown follow-up receipts). No main, runtime, default or hardware changes.

```bash
export PYTHONPATH=/path/to/pinned/checkout
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python probe.py --source /path/to/pinned/checkout --assets /path/to/assets --out new_receipt.json
python anchor_followup.py --source /path/to/pinned/checkout --assets /path/to/assets --receipt new_receipt.json --out new_anchor.json
python trained_followup.py --source /path/to/pinned/checkout --assets /path/to/assets --receipt new_receipt.json --out new_trained.json
python scale_probe.py --source /path/to/pinned/checkout --assets /path/to/assets --span-module ../wave-01-token-span/span.py --out new_scale.json
python rerank_probe.py --source /path/to/pinned/checkout --assets /path/to/assets --original new_receipt.json --small new_anchor.json --scale new_scale.json --out new_rerank.json
python -m unittest -v test_chem_sensory.py
```
