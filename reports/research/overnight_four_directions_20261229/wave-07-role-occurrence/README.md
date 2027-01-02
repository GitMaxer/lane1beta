# Wave 07 — type is not an occurrence; binding order changes real episode ownership
Area 3. Native pin `4aa429014f4a06ddc96b5140081389e98d477b6b`, no native source edits; main checked against pin, no intervening native `ziwago/` changes found. CPU actual Ziwago 4×256, public GPT-2 assets; receipt includes source/asset hash. Not the parallel Frontier03.2/03.3 representation geometry, nor a synthetic role transport witness: this tests the actual native lexical binder and actual trainer writer.

## Localization and hypothesis
In `ziwago/cognition/memory/role_filler.py:76–150`, actual registration owns `filler -> canonical_slot`. `extract_slot_bindings` changes the orientation to the single-valued `canonical_slot -> filler`; for two fillers of one type, later dictionary enumeration overwrites earlier. The canonical rewrite itself correctly matches original spans only and resolves overlap longest-first, but the upstream overwrite has already discarded one filler. E.g. same map entries person→doctor and person→pilot, only reversed registration order:
- “doctor follows pilot” becomes “doctor follows person” vs “person follows pilot”.
- “red valve indicates blue valve” becomes “red component indicates device” vs “device indicates blue component”, with inconsistent overlap.
- Even when no order sensitivity, “doctor follows doctor” and “pilot follows pilot” both become “person follows person”, losing identity. A repeated label is not evidence of shared entity, nor is a lexical type an actor/target relation.
The default physical query preparation actively calls this binder (`flat.py:5424–5445`), and the native trainer obtains its resolved query before the actual episode onset/terminal writer (`flat.py:4383+`). The normal speech path explicitly does not use arcuate pointer rewriting (6182–6189); do not characterize this as a motor decoder bug. Candidate guard and schema-only view discussed below.

## Experiment 1: actual fresh query, registration order intervention
[Predeclared protocol](PLAN.md). Controlled fixture registrations use the actual `register_emergent_stdp_bindings` method and the identical explicit lexical type map in two orders, no claim of automatically acquired types. 26 source prompts across single, distinct same-type fillers, repeated filler, canonical literal, overlapping multiwords, Chinese, NFC/NFD accents, unknown, punctuation, and case. Seeds91/92. Actual native/consistent query paths with two physical query/motor ticks, no learning or episodic stores. 416 runs, **832 actual physical ticks**.

`occurrence.py` records all literal registered source spans as byte offsets + actual BPE token-relative byte pieces, including ambiguous/ineligible candidates; exact single-label native eligibility is read via a detached singleton binder. No broadening beyond native rule. Out of 42 matched spans over unique fixtures, 41 begin inside a BPE token (typically after its leading space); retaining token IDs alone is insufficient to identify exact occurrence. All 416 receipts replay and invert exactly against the observed BPE sequence; source is the native encoder's leading-space + stripped text, not an assertion of preserving external whitespace. Multiple same-type mentions and overlaps defer the entire affected group; canonical-present or native-ineligible labels defer; unrelated unique eligible type can still be substituted. Explicit byte inverse plus full replay detects corrupted pieces or stale observed mapping. Source receipt is not a semantic role parser or a lookup.

| Mode | stock registration-order changes resolved query | guard | changed native physical input / EC / DG / CA3 |
|---|---:|---:|---|
| native | 20/52 | 0/52 | stock 40/40/40/40 of 104 ticks; guard all 0 |
| consistent | 20/52 | 0/52 | stock 40/40/39/39 of 104 ticks; guard all 0 |

All raw source vectors equal between registration orders, all exact role receipts equal. Mesh/spikes unchanged in these fresh comparisons. Guard changes 56/104 stock query results (each mode), but preserves all 24/24 genuine same-mapping single-binding controls exactly in both query and physical traces, each mode. Unknown forms and unlicensed boundaries remain untouched. No quality claim.

## Experiment 2: authentic trainer to actual accepted owner
New seeds93/94, 12 actual native scalable windows per independent run (11 distinct source records + duplicate), identical fixture answer “ready” for all and actual EOS, no answer IDs enter candidate. 16 runs over registration order, mode and guard; full vocab, native `train_wave_with_neuromodulator_reward(... training_modules='hippocampus')`, no SLL training. Actual source occurrence is corpus SHA, JSONL row-byte boundary/digest and window offset; every receipt verifies against actual trainer stimulus BPE, selected native query and terminal writer. Source labels are controlled local registration, not acquired natural semantics.
- **1,920 actual physical ticks**, 192/192 valid writer attempts and 384 actual token intervals. 176 accepted native authoritative episodic owners with exact native address and stored receipt/population hash validation, 16 rejected duplicate attempts (one per run), no invented owner. Query-onset states are 8 physical ticks before terminal write; native chronology still absent.
- The initial two failed instrument setups asserted one rewrite and captured the two detached receipt validation rewrites as well; excluded from counts, logs retained. Corrected hook clears these before invoking native query, then verifies exactly one real rewrite.

| Mode/arm | order changed resolved query / 24 | changed onset EC/DG/CA3/context /24 | changed physical token input /48 | changed stored owner address /22 paired accepted |
|---|---:|---|---:|---:|
| stock native | 12 | 22/22/22/22 | 28 | 20 |
| stock consistent | 12 | 22/20/22/22 | 25 | 20 |
| guard native | 0 | 0/0/0/0 | 0 | 0 |
| guard consistent | 0 | 0/0/0/0 | 0 | 0 |

Source, target sequence, order-independent exact occurrence and raw q held constant. Acceptance count and native owner validation identical between orders; but insertion order alone in a semantically identical registered dictionary physically alters downstream historical memory traces. Guard eliminates that dependence for all paired accepted and all actual intervals in this controlled experiment. Important: native consistency residual does not fix a divergent underlying schema query. This is native hippocampal learning/episodic storage, not full A/B knowledge acquisition or semantic success.

## Experiment 3: separate typed schema from identity (follow-up)
[Predeclared](typed_plan.md). The conservative guard may throw away useful type information. A typed projection replaces each individually native-eligible, nonoverlapping exact occurrence simultaneously *in the schema-only view*; source remains original exact BPE, span identity preserved through inverse (not coreference). Feed only schema to actual native selector (no second rewrite); original BPE owns the existing consistent ordered residual and physical source route. Test new seeds95/96 and 12 disjoint sentences with same or different type schema, including unknown and overlaps, actual local native CA3 imprint bank of unique typed schema observations. Seven distinct typed texts merge into five native CA3 rows; this bank is deliberately not a set of unique source owners. Constant response placeholder in local imprint API; no answer in projection or query. 288 runs, **576 actual native physical ticks**, no learning updates.

| Arm | selected imprinted schema row /48 | 16 same-schema paired contrasts distinct query | all 24 contrast pairs distinct query |
|---|---:|---:|---:|
| stock native |48|0|0|
| guard native |40|0|0|
| typed native |48|0|0|
| stock consistent |48|16|24|
| guard consistent |40|16|24|
| typed consistent |48|16|24|

In this imprinted bank, native cleanup masks registration-order differences: 0/24 changed query in *all* arms; do not claim new projection beats stock in the given bank. All same-schema pairs select the same row. Native physical source collapses every contrast, typed native does not solve this. In all consistent arms, actual physical EC/DG/CA3/context distinguish all 32/32 same-schema and 48/48 total paired query/motor observations, mesh/spikes unchanged. The typed projection recovers the 8/48 guard loss relative to stock at schema retrieval while retaining occurrence/source evidence. It does not improve the stock consistent rank on this fixture, and can't establish semantic identity or generalized role assignment. **The productive design is two views with different contracts**, not wholesale replacement of source vector by a type. Default untouched.

## Scaling: safe matching and cached eligibility
[Protocol](perf_plan.md), 26 actual fixture prompts and explicitly synthetic enlarged registered maps (13, 1,000, 10,000 entries). No physical ticks. Reference scans every learned label with native singleton eligibility; matched-only filters to literal matches first. Compiled read-only index precompiles per-label regex, matches exact native boundary and retains occurrence evidence, verifies map content on every call, rejects stale overlay; equal map with different insertion order accepted. Full receipt parity 26/26 at each of three sizes for both variants. Three timed repeats, medians for batch of 26 prompts, CPU shared environment (not production throughput):

| map entries | native stock extraction ms | reference receipt ms | matched-only ms | compiled receipt ms | compiled build ms |
|---:|---:|---:|---:|---:|---:|
|13|.179|1.315|.903|.615|.335|
|1000|1.157|611.265|528.071|2.585|20.265|
|10000|10.559|6250.497|5600.345|22.772|214.502|

Native extractor has less work/no evidence. At 10k labels compiled warm batch ≈275× faster than naive receipt (different benchmark passes, ratio approximate), ≈2.1× native cost, one-time rebuild ~215 ms, ~.876 ms per prompt in measured batch. This addresses repeated regex compilation thrashing, not guaranteed workload scaling. Still O(dictionary × input length), map equality per query, cache memory/rebuild costs not profiled; no concurrency or production measured. Policy should be a bounded immutable snapshot with explicit invalidation, not silent stale use. Test cached stale rejection and exact receipts.

## Primary research
- Hummel & Biederman (1992), [dynamic binding model](https://pubmed.ncbi.nlm.nih.gov/1502274/): transient binding allows attributes to participate in multiple structures; distinction between common type and instance matters here.
- Hummel & Holyoak / LISA overview, [Relational Reasoning in a Neurally-Plausible Cognitive Architecture](https://www.jstage.jst.go.jp/article/jcss/10/1/10_1_58/_article/-char/en), and [Analogy, explanation, and proof](https://pmc.ncbi.nlm.nih.gov/articles/PMC4222223/): distinct role/filler activations and their propositional binding, not a single filler per type; these models motivate the separation, not a direct validation of literal lexical labels.
- Locatello et al. (2020), [Object-centric learning with Slot Attention](https://arxiv.org/abs/2006.15055): exchangeable representations for different objects, with competitive assignment. A possible future learned mechanism, not what the detached receipt implements.
- [Neurocompositional computing tutorial](https://www.microsoft.com/en-us/research/wp-content/uploads/2022/04/Neurocompositional_computing__tutorial.pdf): separate role (where) from filler (what). In Ziwago, distinguish type, exact occurrence, and learned semantic argument; no claim that a literal type dictionary is sufficient.

## Reproduction and limits
**Total archived successful physical ticks 3,328**, 832+1,920+576; 69 focused/native tests passed across 3 suites. Native source checkout unchanged. No GPU, no end-to-end acquired A/B, no claim of natural language role discovery. The physical query readout tests use synthetic controlled source prompts and explicitly supplied binder types. The writer tests use the authentic native training path and actual accepted owners, not synthetic owner tables; no claim of improved acquired answer quality. Every changed archive checked with SHA256. Use `PYTHONPATH` including pinned source and its dependencies, single CPU threads, actual public assets. `xz -dc receipt.json.xz > receipt.json` (similarly trainer and typed). Example from this directory:
```bash
python probe.py --source /path/pin --assets /path/assets --out receipt.json
python trainer.py --source /path/pin --assets /path/assets --fixture fixture.jsonl --out trainer_receipt.json
python typed_probe.py --source /path/pin --assets /path/assets --out typed_receipt.json
python summarize.py .
python perf.py --assets /path/assets --out perf_receipt.json
python perf_cached.py --assets /path/assets --out perf_cached_receipt.json
```
byte_window.py is the exact detached writer/occurrence certificate reused from wave05. Source-local tests use test_occurrence, test_typed and test_cached. Fixtures contain only project-independent synthetic stimuli.

## Next decision
Keep conservative occurrence guard as an opt-in research candidate, not default (schema loss in guard-only arm). Type-only view plus original ordered residual preserves independent contracts and compensates schema loss, but does not beat existing consistent selection on imprinted bank; test acquired learning before integrating. Next **Area 4**: connect actual native trainer event/occurrence receipts to directed trajectory, not manual local stores or insertion order. Use actual accepted owner and onset address checks, terminal storage clocks, exact source record + window offset, missing/duplicate/evicted owner as boundary; compare legitimate adjacent records and shuffled commits, avoid reconstructing chronology from semantic similarity or group event ID alone. This is the highest-value integration gap after waves04,05,07.
