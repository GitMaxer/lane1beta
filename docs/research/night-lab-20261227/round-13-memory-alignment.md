# Round 13 — held-out role transport versus lexical memory address collisions

Base 24a8da7dc5c1f48e0d96cada9fd6a4a10f3091ee. **Offline diagnostic; E4 I4 C1 R0 = 15.** No production code, slot, original checkpoint, GPU, external model/API, trainer or native weight change.

## Experimental design

A deliberately artificial, declared token sequence language describes three variable role spans:

- reference: `agent performs relation upon object end`
- alternate: `object receives relation from agent end`

Four paired families are used to learn the already-existing native `fit_span_alignment` transport, with no answer IDs, model fitting or independently guessed semantic labels. Both role/filler lengths and relation fillers vary. Twelve evaluation families have entirely disjoint participant **and relation filler** token identities from those four fit families; only grammar markers overlap. Both directions of each evaluation event are independently written into a new synthetic receiver through the actual `DualHippocampus.store_episode`: 24 episodes per receiver, each associated with its own opaque synthetic receipt token never seen in queries or fit. The evaluator consequently tests **generalization of cue transport to held-out families, not zero-shot acquisition of facts absent from memory**.

Three CPU owner seeds (7,19,31), real `CompositionalVSABPEEncoder` using a local tiny vocabulary of already-declared sensor IDs, native `Flat.compute_stimulus_vec64` with prewarmed cache and explicit temporal bypass, native DG/CA3, DHT multiprobe, native Pool C `language_evidence`. No mocked memory ranking or supplied query-answer labels. Synthetic memory stores use native CA3 self-association; repeated observation of an event creates within-event sequence evidence with no cross-family sequence bridges. The sequence-free experiment is a separate negative control. No GPT-2 BPE segmentation, native full cortical physical ticking, G3, EOS or language generation claim.

All raw and aligned observations are made on **the same memory and sensory owner**, with complete raw snapshot SHA checks before/after each. Every paired directional query includes its opposite-role distractor built from the same bag of tokens. A multiset Jaccard reference explicitly reports tied top IDs; it never guesses via arbitrary order. A novel relation with known participants, plus an unrecognized grammatical marker, tests absence of matching episodic truth. These negatives have no target; any native recall/vote is an *unsupported candidate*, not a correct answer or a production safety violation.

## Readout results

In the sequence-free control, 144 positive queries and 72 negative queries across three owners (432 actual raw/transported observations, exact same-owner state throughout). Every positive multiset lexical ranking tied with at least one distractor. Alternate-view DHT top-1 10/72 raw → 71/72 transported; canonical upper bound 71/72. Top-five 29/72 → 72/72. Active canonical assertions recovered 36/36; swapped canonical 35/36. All Pool C results have no informative sequence prediction and cast no votes. This is a gate failure control rather than an improvement in actual language generation.

The native transport maps all recognized alternate inputs to their exact canonical sensor IDs, including unseen role span lengths. Unknown template passes through unchanged. Novel relation syntax can be recognized but the novel relation has no matching stored address; role syntax correctness does not demonstrate content correctness.

### Repeated-observation sequence control: real Pool C candidate votes

| Probe (36 per group across 3 receivers) | Raw DHT top1 | Transported DHT top1 | Raw Pool C top1 | Transported Pool C top1 |
|---|---:|---:|---:|---:|
| Canonical forward | 36 | 36 | 35 | 35 |
| Alternate forward | 8 | 36 | 9 | 35 |
| Canonical reverse | 35 | 35 | 34 | 34 |
| Alternate reverse | 2 | 35 | 3 | 34 |
| **Alternate total** | **10/72** | **71/72** | **12/72** | **69/72** |

Native address top-five 29/72 → 72/72 on alternate forms. Across both controls, each one of the 72 aligned alternate observations is **exactly equal to the full corresponding direct canonical receipt**: query raw SHA, DHT IDs/scores, EC similarity, Pool C gate diagnostics and votes, all exact prior/after owner hashes. No intervention in the weights of an evaluated receiver. Total 864 actual native observations, zero same-owner hash changes.

**Critical negative finding:** All 72 absent queries returned at least one DHT candidate and, when informative sequence state existed, all 72 returned nonempty Pool C support on *both* raw and aligned arms. The sequence-free control had all zero Pool C votes, not false-support suppression learned by transport. Unknown marker unchanged exactly; novel relation transported correctly as syntax but maintained no actual matching stored input. The transport is a learned direction-preserving address canonicalization, not a semantic authority gate. Pool C's "supported" is the presence of positive retrieval evidence, not truth.

Descriptive threshold-free separation of max Pool C vote (72 alternate positives versus 72 absent negatives, pooled across seed replicas) improves from AUC 0.565 to 0.991. Positive native target-versus-strongest-wrong-token margin median −0.011514 → +0.030164, positive margin count 12→69/72. Positive max-vote median 0.035405→0.358752; absent max-vote median 0.032210→0.047560. Aligned positive minimum 0.199685 overlaps absent maximum 0.362383: even this synthetic construction does **not** justify perfect threshold separation. AUC is descriptive on correlated paired toy examples, not an independent reliability estimate. No threshold selected or installed.

## Implication for TRACE-FIRST training (proposal only)

Use paired active/passive or dialectical forms with different lexical order, directional inverses containing the same fillers, held-out **entire** participant/relation families, and relation-substitution negatives with known entities but absent facts. Track separately: (1) exact sensor/address alignment, (2) native top-k owner recall, (3) actual CA3/prefix and Pool C candidacy, (4) correct-target margin against the strongest *actual* competitor, (5) unsupported-negative vote mass, and ultimately (6) held-out native free generation and warmup integrity. Require calibration and test families not overlap in fitting any abstention criterion. Preserve canonicalized vs raw control and same-organism exact state; a new paired map belongs outside the live path until independently validated.

The large address improvement is the expected payoff of correcting ordered cue equivalence in an **intentionally simple template language**. It is not evidence that arbitrary natural language paraphrases canonicalize, that new facts were inferred, or that G3 generalizes. Opposite role variants are already present in native toy memory. No need to install a new mechanism in the organism or retrain its full weights on these findings.

## Reproduction and tests

`PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python docs/research/night-lab-20261227/round-13-memory-alignment.py`; add `--no-repeat` for the sequence-free control. Actual native CPU fixture independent of private assets. Complete machine evidence for both controls is attached as compact JSON; owner hashes include process-local identity metadata where the native schema retains it, so do not insist on cross-process owner hash equality. Within run all full before/after hashes exactly match.

Four new tests for disjoint calibration/target identity, exact complete native receipt parity across transported and canonical views including reverse direction, negative template/absence distinction, and same-owner state integrity. Relevant targeted tests (role alignment, transport, spans, query parity and memory prefix): **58 passed, no failures** (13.52s, CPU). No claim of production performance or G3 validation.
