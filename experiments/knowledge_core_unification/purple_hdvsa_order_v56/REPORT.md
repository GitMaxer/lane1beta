# P56 — ordered source witness versus physical role encoding

## Question

P53 observed exact aliases when an actual role's source BPE span is permuted: `amax` over constituent SDRs disregards order and repeated occurrences. P56 tests an **optional** slot-relative source code and a conservative separate ordered identity witness; do not activate either in the organism. The existing query_preparation ordered residual covers a different 64D whole-query sensory route; this experiment tests the 2048-dimensional sparse role slot of the existing knowledge-pack component, not a rewrite of query chronology. Purple current f924d216a1c37f68e9a94b01c99a0d4a059f415f and common 4b3c39f0d51390fadbec9e7b0521d6777ab43c61. Exact encoder/role source SHA match P53. Sources: relative positions and shift-equivariance HD archive #563/#709, and Kanerva #390; implementation is a simple controlled alternative, not reproduction of these papers.

## Native component protocol

Same official GPT-2 assets and archived actual CA3 component receipt as P53 (pinned SHA `218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a`). CPU Torch2.6.0+cpu, actual CompositionalVSABPEEncoder seeds71/72, actual native role_vsa bundle and role_trace, actual 516D projector initializer. Compare unshifted OR (existing component union), per-token cyclic roll17*i within each 256-bin block followed by OR (relative to first token in role span), and 17*(absolute raw source offset+i) roll followed by OR. No additional candidate access. All are 2048-bit binary shapes, 256 bytes if bit-packed, actual FP32 tensor8,192 B; sparse active-bin count can differ; no equal spike cost or memory-life-cycle claim. Fixed bounded span length1–32 and absolute offset0–224, no fitting. Separately compare length-framed SHA256 of ordered original span IDs versus SHA256 of sorted multiset, exactly32-byte digests, unknown collisions remain possible, no attribution of semantic meaning or authority to digest.

Archive categories exact30, licensed active/passive equivalence60, one-facet replacement60, active role reversals60, passive role reversals60 (270 paired receipt records, not independent samples). Reuse supplied grammar, including canonical ACTION token for passive mappings, constant OBJECT punctuation slot. Exclude unknown or negated/tail cases from the claim. Independent within each seed adversarial permutations of source-token inventory (three patterns per pair of 16 token IDs), three repetition-changing patterns per pair, plus observed multi-token actual source-span reversals. These are synthetic alterations using actual native token encoder, not corpus semantics.

| Source distinction | Existing union | Relative OR | Absolute OR | Ordered digest | Multiset digest |
|---|---:|---:|---:|---:|---:|
| Observed span reversal pairs /12 | 0 | 12 | 12 | 12 | 0 |
| Constructed same-multiset permutations /720 | 0 | 720 | 720 | 720 | 0 |
| Constructed repeated-token changes /720 | 0 | 720 | 720 | 720 | 720 |

Source-order-sensitive coding solves these exact-address aliases at the tested width; the benefit over unordered digest on permutations is not due to added digest bytes. Repetition multiplicity alone is distinguishable by multiset witness, so not unique to order. The hash is a lexical identity witness, not a learnable distributed representation.

| Canonical transfer check | Existing union | Relative OR | Absolute OR |
|---|---:|---:|---:|
| Repeated identical scene bundle /30 | 30 | 30 | 30 |
| Active/passive equivalent bundle /60 | 60 | 60 | 0 |
| Active/passive equivalent native cleaned traces /240 | 240 | 240 | 0 |
| Replacement retains unchanged native traces /180 | 180 | 180 | 12 |
| Replacement distinguishes changed role traces /60 | 60 | 60 | 60 |
| Active role reversals retains unchanged traces /120 | 120 | 120 | 108 |
| Passive role reversals retains unchanged traces /120 | 120 | 120 | 0 |
| Each role reversal distinguishes changed traces /120 | 120 | 120 | 120 |

Column comparisons also captured in results.json; 516D columns are detached native initializer geometry, not physical SLL feature or learned decision. Relative invariance follows identical canonical slot contents and indices; it does not prove learning of unknown grammar or paraphrase. Relative **changes 516/2160** native trace byte comparisons versus current union across both source endpoints (120/480 for active/passive equivalences), absolute changes2160/2160. It is not safe to substitute a distinct positional physical code into an acquired owner and claim old knowledge remains unchanged. Binding before aggregation improves exact order identity but changes representation downstream; P47 and V17f make this an especially important guard.

## Conservative reference: preserve current anchor, separate exact identity

WitnessRegistry stores existing native union code unchanged; separate exact ordered lexical span digest by owner/role/current externally trusted receipt (source digest, ordered span digest, epoch). It checks original raw source contains span exactly, valid token IDs, known role, current owner and epoch before admission. Reordered span with same union is a new *lexical witness*, not an overwrite; repeat of identical lexical span leaves anchor bytes unchanged. Does not merge or establish semantic equivalence, fact or occurrence identity; distinct contexts that share a lexical span still require separate actual owner/fact/occurrence evidence. Grant is explicitly simulated, no cryptographic native authority binding. Per seed registration tests actual native union collision: distinct alias witnessed without rewriting original2/2; exact repeat preserves both code entries2/2; 10 wrong-owner/stale/source/role/digest grants refused; 2 absent raw source spans refused; 8 invalid spans rejected. No mutation to encoder base SDR bins, projection, module offsets, BPE trees or vocabulary in2/2 encoders. Registration helper is a detached store, no actual CA3/W/clock, no physical ticks and no claim native registration or authorization is solved. Separate sidecar retains physical source anchor exactly, but may increase storage and admission bookkeeping; explicit hashes and duplicated FP32 aggregate references in this implementation are not an optimized memory layout.

## Decision and limitations

Prefer source identity witness separate from unchanged physical input for next actual owner registration test; relative role encoding is a carefully bounded candidate only after testing how actual native read/credit changes with acquired A. Absolute positions are a poor substitute for role-relative contents across legal wrappers. OR loses multiplicity/ordering by design; shifted OR still has possible aliases and saturation at high load. Capacity, long spans, unknown grammar, semantic similarity, runtime costs, learned EOS and old/new acquisition not evaluated. This is native source/role component execution with archived source IDs, not trained checkpoints, full-vocab generation or biological proof. No main/shared/default modifications. Fixed qualification assertions require the exact measured registration and transfer counts; two full runs byte-identical.

## Reproduce

From repository root, pinned source files retained and public assets installed:
```bash
PYTHONPATH="$PWD" python experiments/knowledge_core_unification/purple_hdvsa_order_v56/run.py \
 reports/research/ca3_role_certificate_20261229/receipt.json.gz /path/to/data/gpt2 \
 --out /tmp/p56.json
cmp /tmp/p56.json experiments/knowledge_core_unification/purple_hdvsa_order_v56/results.json
```
